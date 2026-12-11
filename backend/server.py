"""ARGUS MBI app API: upload a video, follow every step live, read the results, then match,
save, search every upload and compare people on request.

Run: uvicorn backend.server:app --host 127.0.0.1 --port 8800
Set ARGUS_DATA_DIR to use another data folder (for testing).
"""

import asyncio
import json
import os
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import report
from backend.ai import AIOffline, OllamaClient
from backend.assistant import Assistant
from backend.assistant_tools import Tools
from backend.enhance import zoom_box
from backend.jobs import FINISHED, Engine, Job
from backend.store import DemoStore, parse_source
from pipeline import __version__
from pipeline.config import load_config, resolve_path

cfg = load_config("app")
if os.environ.get("ARGUS_DATA_DIR"):
    cfg["data_dir"] = os.environ["ARGUS_DATA_DIR"]
store = DemoStore(cfg)
engine = Engine(cfg, store)
ai = OllamaClient(cfg.get("ai") or {})
assistant = Assistant(ai, engine, store)

app = FastAPI(title="ARGUS MBI", version=__version__)
app.add_middleware(CORSMiddleware, allow_origins=cfg["cors_origins"], allow_methods=["*"], allow_headers=["*"])
app.mount("/media", StaticFiles(directory=store.jobs), name="media")

MAX_SEARCH = 100
MAX_NAME = 80
MAX_NOTES = 20000
MAX_QUESTION = 2000
MAX_HISTORY = 40
BEST_KEYS = ("image", "iris", "iris_px", "sharpness", "grade", "t")
SUCCESS_DIR = "outputs/experiments/success"
TOOL_BUTTONS = {"take_picture", "show_frame", "get_identity", "search_everywhere", "summarize_video"}


class NameIn(BaseModel):
    name: str


class SaveIn(BaseModel):
    subject: str | None = None


class NotesIn(BaseModel):
    text: str


class VideoIn(BaseModel):
    title: str | None = None
    location: str | None = None


class ChatLine(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskContext(BaseModel):
    job: str | None = None
    person: int | None = None
    time: float | None = None


class AskIn(BaseModel):
    messages: list[ChatLine]
    context: AskContext | None = None


class ToolIn(BaseModel):
    name: str
    args: dict[str, str] = {}
    context: AskContext | None = None


class ZoomIn(BaseModel):
    t: float
    box: list[float]
    side: str = ""


def get_job(job_id: str) -> Job:
    job = engine.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job")
    return job


def people_summary(job: Job, names: dict) -> dict:
    """How many people a video has, and the saved IDs found in it (saved here or matched)."""
    people = (job.result or {}).get("people", [])
    ids, seen = [], set()
    for p in people:
        m = p.get("match") or {}
        subject = p["subject"] or (m.get("best", "") if m.get("matched") else "")
        if subject and subject not in seen:
            seen.add(subject)
            ids.append({"subject": subject, "name": names.get(subject, ""), "saved": bool(p["subject"])})
    return {"tracked": len(people), "with_eyes": sum(1 for p in people if p["captures"]), "ids": ids}


def job_info(job: Job, names: dict | None = None) -> dict:
    """Job summary, who is in it, and whether its eye data exists (uploads from before it was saved have none)."""
    return {**engine.info(job), "eye_data": store.has_templates(job.id),
            "people": people_summary(job, store.names() if names is None else names)}


def source_person(src: dict | None) -> dict | None:
    """The person in a video that a saved ID came from; None when that video is gone."""
    job = engine.jobs.get(src["job"]) if src else None
    if job is None or job.result is None:
        return None
    return next((p for p in job.result["people"] if p["person"] == src["person"]), None)


def best_eyes(person: dict | None) -> dict:
    """Best kept picture of each eye, with its iris map and quality."""
    out = {}
    for side in ("right", "left"):
        cap = next((c for c in (person or {}).get("captures", []) if c["side"] == side), None)
        if cap:
            out[side] = {k: cap.get(k) for k in BEST_KEYS}
    return out


def call(fn, *args):
    try:
        return fn(*args)
    except LookupError as err:
        raise HTTPException(404, str(err))
    except ValueError as err:
        raise HTTPException(409, str(err))


def person_ref(ref: str) -> tuple[str, int]:
    job_id, _, pid = ref.rpartition(":")
    if not job_id or not pid.isdigit():
        raise HTTPException(400, "Use <job id>:<person>")
    return job_id, int(pid)


@app.get("/api/health")
def health():
    return {"version": __version__, "device": engine.device, "model": engine.model.name,
            "match_line": round(engine.match_line, 4), "subjects": len(store.load_gallery().names),
            "queued": engine.queue.qsize(), "data_dir": str(store.root)}


@app.get("/api/ai/status")
def ai_status():
    return ai.status()


@app.post("/api/ask")
def ask(body: AskIn):
    last = body.messages[-1] if body.messages else None
    if last is None or last.role != "user" or not last.content.strip() or len(last.content) > MAX_QUESTION:
        raise HTTPException(400, f"Ask a question of up to {MAX_QUESTION} characters")
    history = [{"role": m.role, "content": m.content[:MAX_QUESTION * 4]} for m in body.messages[-MAX_HISTORY:]]
    context = body.context.model_dump() if body.context else None
    try:
        return assistant.ask(history, context)
    except AIOffline as err:
        raise HTTPException(503, str(err))


@app.post("/api/tools")
def run_tool(body: ToolIn):
    """Runs one assistant tool directly for the app's tool buttons; no AI is used."""
    if body.name not in TOOL_BUTTONS:
        raise HTTPException(400, f"Unknown tool {body.name}")
    ctx = body.context or AskContext()
    tools = Tools(engine, store, ai, ctx.job, person=ctx.person, now=ctx.time)
    started = time.monotonic()
    result = tools.run(body.name, body.args)
    return {"tool": body.name, "args": body.args, "result": result, "error": result.get("error", ""),
            "cards": tools.cards, "actions": tools.actions, "seconds": round(time.monotonic() - started, 2)}


@app.post("/api/jobs")
async def create_job(video: UploadFile = File(...), location: str = "", title: str = ""):
    ext = Path(video.filename or "video.mp4").suffix.lower() or ".mp4"
    if ext not in cfg["video_types"]:
        raise HTTPException(400, f"Unsupported video type {ext}")
    job_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    path = store.job_dir(job_id) / f"video{ext}"
    limit, written = cfg["max_upload_mb"] * 1024 * 1024, 0
    with open(path, "wb") as f:
        while chunk := await video.read(1 << 20):
            written += len(chunk)
            if written > limit:
                f.close()
                shutil.rmtree(path.parent, ignore_errors=True)
                raise HTTPException(413, f"Video larger than {cfg['max_upload_mb']} MB")
            f.write(chunk)
    return job_info(engine.submit(job_id, path, video.filename or path.name, location, title))


@app.get("/api/jobs")
def list_jobs():
    names = store.names()
    return sorted((job_info(j, names) for j in engine.jobs.values()), key=lambda j: j["created"], reverse=True)


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str):
    job = get_job(job_id)
    return {**job_info(job), "result": engine.with_names(job.result)}


@app.put("/api/jobs/{job_id}")
def update_job(job_id: str, body: VideoIn):
    call(engine.update_video, job_id, body.title, body.location)
    return job_info(get_job(job_id))


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    return {"deleted": job_id, "moved_to": call(engine.delete, job_id)}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    call(engine.cancel, job_id)
    return job_info(get_job(job_id))


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str):
    job = get_job(job_id)
    if not job.video or not job.video.exists():
        raise HTTPException(404, "Video not found")
    return FileResponse(job.video)


@app.post("/api/jobs/{job_id}/zoom")
def zoom(job_id: str, body: ZoomIn):
    """Zooms into a box drawn on the frame at time t and checks any eye inside it."""
    job = get_job(job_id)
    if len(body.box) != 4:
        raise HTTPException(400, "Use a box as [x1, y1, x2, y2] in video pixels")
    if not job.video or not job.video.exists():
        raise HTTPException(404, "Video not found")
    shot = call(zoom_box, engine, job, body.t, tuple(body.box), body.side)
    return {"type": "enhance", "job": job.id, "video": job.code, "person": 0, **shot}


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, after: int = 0):
    job = get_job(job_id)

    async def stream():
        n = after
        while True:
            while n < len(job.events):
                yield f"data: {json.dumps(job.events[n])}\n\n"
                n += 1
            if job.status in FINISHED and n >= len(job.events):
                yield f"data: {json.dumps({'type': 'end', 'status': job.status})}\n\n"
                return
            await asyncio.sleep(0.1)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/jobs/{job_id}/people/{pid}/match")
def match_person(job_id: str, pid: int):
    return call(engine.match, job_id, pid)


@app.get("/api/jobs/{job_id}/people/{pid}/search")
def search_person(job_id: str, pid: int, limit: int = 30):
    return call(engine.search_all, job_id, pid, min(limit, MAX_SEARCH))


@app.post("/api/jobs/{job_id}/people/{pid}/save")
def save_person(job_id: str, pid: int, body: SaveIn):
    return call(engine.save, job_id, pid, body.subject)


@app.get("/api/compare")
def compare(a: str, b: str):
    return call(engine.compare, person_ref(a), person_ref(b))


@app.get("/api/report")
def get_report():
    return report.build(engine, store)


@app.get("/api/report/success")
def get_success():
    """The saved success score from scripts.success_score, with its history."""
    out = report.success(resolve_path(SUCCESS_DIR))
    if out is None:
        raise HTTPException(404, "No success score yet. Run: python -m scripts.success_score")
    return out


@app.get("/api/notes")
def get_notes():
    return {"text": store.read_notes()}


@app.put("/api/notes")
def put_notes(body: NotesIn):
    if len(body.text) > MAX_NOTES:
        raise HTTPException(413, f"Notes are limited to {MAX_NOTES} characters")
    store.write_notes(body.text)
    return {"text": body.text, "saved": datetime.now().isoformat(timespec="seconds")}


@app.get("/api/export/eyes.zip")
def export_eyes():
    name = f"argus-eyes-{datetime.now():%Y%m%d-%H%M}.zip"
    return Response(report.eyes_zip(engine, store), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/subjects")
def subjects():
    names, out = store.names(), {}
    for entry in store.load_gallery().entries:
        job_id, pid = parse_source(entry["source"])
        s = out.setdefault(entry["name"], {"subject": entry["name"], "name": names.get(entry["name"], ""),
                                           "enrollments": 0, "sources": []})
        s["enrollments"] += 1
        if job_id in engine.jobs:
            s["sources"].append({"job": job_id, "person": pid})
    for s in out.values():
        s["sources"].sort(key=lambda x: not store.has_templates(x["job"]))
        first = s["sources"][0] if s["sources"] else None
        s["eye"] = store.first_eye(f"{first['job']}:person_{first['person']}") if first else None
        person = source_person(first)
        s["face"] = person.get("face") if person else None
        s["best"] = best_eyes(person)
        s["seen"] = engine.seen(s["subject"])
    return sorted(out.values(), key=lambda s: s["subject"])


@app.put("/api/subjects/{subject}")
def name_subject(subject: str, body: NameIn):
    if subject not in store.load_gallery().names:
        raise HTTPException(404, "No such subject")
    store.set_name(subject, body.name[:MAX_NAME])
    return {"subject": subject, "name": body.name.strip()[:MAX_NAME]}