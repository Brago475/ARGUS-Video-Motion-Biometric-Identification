"""Tools the ARGUS assistant can call. They run the same functions as the app's buttons.

Tools read results, run matching, searching and comparing, look at video frames, and control the
Workspace (open a video, play or pause it, change its speed, jump, follow a person). None of them
save, delete or rename anything; saving people and deleting videos stay with the person using the
app. Each tool returns facts for the model, cards (faces, eyes, frames) for the app to show, and
actions for the app to carry out in the Workspace.

"this" as a video or person means the open video or the selected person, and "now" as a time means
the video time in the app. Times can be 1:20.5, 1.20.5, 80.5 or a frame like "frame 192".
show_frame is for the app's tool buttons only: it saves the boxed frame without asking the model.
"""

import base64
import re
from pathlib import Path

import cv2

from backend.enhance import take
from backend.jobs import Engine, Job, eye_px
from backend.store import DemoStore, parse_source

SIDES = ("right", "left")
MAX_VIDEOS = 50
MAX_HITS = 5
SPLIT_SLACK = 2
MIN_SPEED = 0.1
MAX_SPEED = 2.0
DEFAULT_FPS = 30.0
IN_VIEW_SLACK = 0.25
FRAME_MAX_W = 1280
FRAME_JPEG = [cv2.IMWRITE_JPEG_QUALITY, 88]
BOX_BGR = (191, 212, 45)
LOOK_PROMPT = ("This is one eye cut from a video, used for iris recognition. In two or three short sentences, "
               "say whether the iris is clearly visible, whether the picture is sharp or blurry, and anything "
               "covering it such as eyelids, lashes, glasses, glare or reflections. Describe only what you see.")

OPEN_WORDS = {"", "none", "this", "current", "now", "open", "here", "thisvideo", "currentvideo", "openvideo"}
SELECTED_WORDS = {"", "none", "this", "selected", "him", "her", "them", "current", "thisperson", "selectedperson"}
NOW_WORDS = {"", "none", "null", "now", "current", "currenttime", "videotimenow"}
FRAME = re.compile(r"frame\s*#?\s*(\d+)")
SAVED_ID = re.compile(r"ARG-[A-Z0-9]{4}-[A-Z0-9]{6}")
BUTTON_ONLY = {"show_frame"}


def _text(name: str, description: str, **props: str) -> dict:
    """Ollama tool spec where every argument is a required string."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(props),
                       "properties": {k: {"type": "string", "description": v} for k, v in props.items()}}}}


def _word(value) -> str:
    return re.sub(r"\W", "", str(value)).lower()


def _area(b: dict) -> float:
    x1, y1, x2, y2 = b["box"]
    return (x2 - x1) * (y2 - y1)


VIDEO = "Video ID like V040, or this for the open video"
PERSON = "Person in that video like P01, a saved ID, or this for the selected person"
TIME = "Time like 1:20.5, 1.20.5 or 13.2 (seconds), a frame like frame 192, or now for the video time now"

SPECS = [
    _text("list_videos", "All processed videos with their ID, name, location, upload date and time, people count and saved IDs "
          "found, newest first, plus which video is the oldest and which is the newest."),
    _text("open_video", "Open a video in the Workspace so the user sees it. Use before playing, jumping or following in "
          "another video. Do not use for the video already open.", video=VIDEO),
    _text("play_video", "Play or pause the video open in the Workspace.", video=VIDEO, state="play or pause"),
    _text("set_speed", "Set the playback speed of the open video: 1 is normal, 0.5 is half speed, 0.25 is very slow, 2 is "
          "double. \"Slow down\" means 0.5 unless the user gives a number.", video=VIDEO, speed="Speed like 0.5"),
    _text("video_people", "Everyone tracked in one video: person number, saved ID, time in view, eye pictures and iris size.",
          video=VIDEO),
    _text("get_identity", "Match one person against every saved ID and return the best ID, score and verdict.",
          video=VIDEO, person=PERSON),
    _text("search_everywhere", "Search every upload, saved or not, for the people closest to this person. Use it for "
          "where else a tracked person was seen.", video=VIDEO, person=PERSON),
    _text("compare_people", "Compare two people eye by eye and say whether they are the same person.",
          video_a="Video ID of the first person", person_a="First person, like P01",
          video_b="Video ID of the second person", person_b="Second person, like P02"),
    _text("get_iris_quality", "Best right and left eye of a person: iris size, sharpness, quality grade, and whether "
          "the eyes are big enough to decide same or different.", video=VIDEO, person=PERSON),
    _text("look_at_eye", "Look at the actual best eye picture of a person and describe what is visible.",
          video=VIDEO, person=PERSON, side="right or left"),
    _text("find_id", "Where a saved ID like ARG-7K2M-4QX9TB was saved and seen, with videos, locations and dates. "
          "Use it first whenever the user names a saved ID.", subject="Saved ID like ARG-7K2M-4QX9TB"),
    _text("summarize_video", "Timeline of one video: who appears in order, when they enter and leave, eye pictures, "
          "iris size and saved IDs. Use it to summarize a video.", video=VIDEO),
    _text("look_at_frame", "Look at the actual video frame at a time, with every tracked person boxed and labeled, "
          "and answer a question about it. Also moves the open video to that time.",
          video=VIDEO, time=TIME, question="What to look for in the frame"),
    _text("take_picture", "Take a picture of a person at a time in the video and zoom in on their eye: finds the eye the way "
          "processing does and checks the iris size, sharpness and whether it is big enough to decide. Use when the user "
          "asks to take a picture, zoom in, enhance, or check an eye at a moment. With this as the person, uses the "
          "person in view if the selected person is not. If a named person is not in view at that time, uses the nearest "
          "moment they are. If no eye is found, returns the head area enlarged with eye_found false.",
          video=VIDEO, time=TIME, person=PERSON, side="right, left or best"),
    _text("jump_to", "Move the open video to a time, pause it, and select a person if one is given and in view "
          "(use \"none\" for no person).", video=VIDEO, time=TIME, person="Person like P03, or none"),
    _text("follow_person", "Show only one person's boxes on the open video, or \"all\" to show everyone again. "
          "The person can be a tracked person like P03 or a saved ID like ARG-7K2M-4QX9TB.",
          video=VIDEO, person="Person like P03, a saved ID, or all"),
]
TOOL_NAMES = {s["function"]["name"] for s in SPECS} | BUTTON_ONLY


def pid(n: int) -> str:
    return f"P{n:02d}"


def seconds(value: str) -> float:
    """Reads 13.2, 0:13.2, 1:05 or "13 seconds" as seconds."""
    text = str(value).strip().lower().replace("seconds", "").replace("second", "").replace("sec", "").replace("s", "")
    parts = [p for p in text.split(":") if p.strip()]
    try:
        total = 0.0
        for part in parts:
            total = total * 60 + float(part)
    except ValueError:
        raise ValueError(f"Can't read the time {value}; use a time like 0:13.2") from None
    return total


def stamp(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


class Tools:
    def __init__(self, engine: Engine, store: DemoStore, client, open_job: str | None = None,
                 person: int | None = None, now: float | None = None):
        self.engine, self.store, self.client = engine, store, client
        self.open_job = open_job
        self.selected_job = open_job
        self.person = person
        self.now = now
        self.cards: list[dict] = []
        self.actions: list[dict] = []

    # Lookups

    def _job(self, video: str) -> Job:
        ref = str(video).strip()
        if _word(ref) in OPEN_WORDS:
            job = self.engine.jobs.get(self.open_job or "")
            if job is None or job.result is None:
                raise LookupError("No video is open; use an ID like V040")
            return job
        for job in self.engine.jobs.values():
            if job.result is not None and ref.lower() in (job.id.lower(), job.code.lower()):
                return job
        raise LookupError(f"No finished video {ref}; use an ID like V040")

    def _person(self, job: Job, person: str) -> dict:
        saved = SAVED_ID.search(str(person).upper())
        if saved:
            found = next((p for p in job.result["people"] if self._saved_id(p) == saved.group(0)), None)
            if found is None:
                raise LookupError(f"{saved.group(0)} is not in {job.code}; use find_id to see where it was seen")
            return found
        digits = re.sub(r"\D", "", str(person))
        if not digits:
            if _word(person) in SELECTED_WORDS and self.person is not None and job.id == self.selected_job:
                digits = str(self.person)
            else:
                raise LookupError(f"Can't read person {person}; use a number like P01, or this for the selected person")
        found = next((p for p in job.result["people"] if p["person"] == int(digits)), None)
        if found is None:
            raise LookupError(f"No person {pid(int(digits))} in {job.code}")
        return found

    def _saved_id(self, p: dict) -> str:
        m = p.get("match") or {}
        return p["subject"] or (m.get("best", "") if m.get("matched") else "")

    def _eye(self, p: dict, side: str) -> dict | None:
        return next((c for c in p["captures"] if c["side"] == side), None)

    def _person_card(self, job: Job, p: dict) -> dict:
        eyes = {}
        for side in SIDES:
            c = self._eye(p, side)
            if c:
                eyes[side] = {"image": c["image"], "iris": c["iris"], "iris_px": c.get("iris_px"), "grade": c["grade"]}
        return {"type": "person", "job": job.id, "video": job.code, "person": p["person"], "id": self._saved_id(p),
                "face": p.get("face"), "eyes": eyes}

    def _decidable(self, px: float) -> bool:
        return px >= self.engine.decide_px

    def _open(self, video: str) -> Job:
        """The video open in the app; playing, jumping and following only work on that one."""
        job = self._job(video)
        if job.id != self.open_job:
            opened = self.engine.jobs.get(self.open_job or "")
            raise LookupError(f"{job.code} is not open in the app"
                              + (f"; {opened.code} is open" if opened else "; no video is open")
                              + ". Call open_video first.")
        return job

    def _duration(self, job: Job) -> float:
        r = job.result
        return float(r.get("full_video_s") or r.get("video_s") or 0.0)

    def _fps(self, job: Job) -> float:
        cap = cv2.VideoCapture(str(job.video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps if fps and fps > 0 else DEFAULT_FPS

    def _time(self, job: Job, value: str) -> float:
        """A time inside the video from now, a frame number, 1:20.5, 1.20.5, 1.20 (as 1:20) or seconds."""
        length = self._duration(job)
        text = re.sub(r"^(at|to)\s+", "", str(value).strip().lower())
        frame = FRAME.search(text)
        if _word(text) in NOW_WORDS:
            if self.now is None or job.id != self.selected_job:
                raise ValueError("No time given and the video time is unknown; use a time like 0:13.2")
            t = self.now
        elif frame:
            t = int(frame.group(1)) / self._fps(job)
        else:
            if ":" not in text:
                parts = text.split(".")
                if len(parts) == 3 and all(p.isdigit() for p in parts):
                    text = f"{parts[0]}:{parts[1]}.{parts[2]}"
                elif (len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[0]) > 0
                      and len(parts[1]) == 2 and int(parts[1]) < 60
                      and (not length or int(parts[0]) * 60 + int(parts[1]) <= length + 0.5)):
                    text = f"{parts[0]}:{parts[1]}"
            t = seconds(text)
            whole, _, rest = text.partition(":")
            if (length and t > length and whole.isdigit() and int(whole) > 0 and rest.isdigit()
                    and float(f"{whole}.{rest}") <= length):
                t = float(f"{whole}.{rest}")
        if length and t > length + 0.5:
            raise ValueError(f"{job.code} is only {stamp(length)} long")
        return min(max(0.0, t), length) if length else max(0.0, t)

    def _boxes_at(self, job: Job, t: float) -> list[dict]:
        """Tracked people in the processed frame closest to time t."""
        frames = [e for e in job.events if e.get("type") == "frame"]
        if not frames:
            return []
        return min(frames, key=lambda e: abs(e["t"] - t)).get("people", [])

    def _in_view(self, job: Job, person: int, t: float) -> float:
        """Time t if the person is boxed near it, otherwise the nearest processed moment they are boxed."""
        seen = [e["t"] for e in job.events
                if e.get("type") == "frame" and any(b.get("id") == person for b in e.get("people", []))]
        if not seen:
            return t
        near = min(seen, key=lambda s: abs(s - t))
        return t if abs(near - t) <= IN_VIEW_SLACK else float(near)

    def _frame(self, job: Job, t: float) -> tuple[bytes, list[dict], str]:
        """The frame at time t with every tracked person boxed, saved to the video's frames/ folder."""
        cap = cv2.VideoCapture(str(job.video))
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, image = cap.read()
        cap.release()
        if not ok:
            raise LookupError(f"Can't read {job.code} at {stamp(t)}")
        boxes = self._boxes_at(job, t)
        fs = max(0.6, image.shape[1] / 900)
        for b in boxes:
            x1, y1, x2, y2 = (int(v) for v in b["box"])
            cv2.rectangle(image, (x1, y1), (x2, y2), BOX_BGR, max(2, int(fs * 2)))
            cv2.putText(image, pid(b["id"]), (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, fs, BOX_BGR, max(1, int(fs * 2)))
        if image.shape[1] > FRAME_MAX_W:
            image = cv2.resize(image, (FRAME_MAX_W, round(image.shape[0] * FRAME_MAX_W / image.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", image, FRAME_JPEG)
        name = f"{int(t * 1000):07d}.jpg"
        folder = self.store.jobs / job.id / "frames"
        folder.mkdir(exist_ok=True)
        (folder / name).write_bytes(buf.tobytes())
        url = f"/media/{job.id}/frames/{name}"
        self.cards.append({"type": "frame", "video": job.code, "t": round(t, 2), "image": url,
                           "people": [pid(b["id"]) for b in boxes]})
        if job.id == self.open_job:
            self.actions.append({"type": "seek", "t": round(t, 2), "person": None})
        return buf.tobytes(), boxes, url

    # Tools

    def list_videos(self) -> dict:
        done = [j for j in self.engine.jobs.values() if j.result is not None]
        by_age = sorted(done, key=lambda j: j.created)
        videos = []
        for job in list(reversed(by_age))[:MAX_VIDEOS]:
            people = job.result.get("people", [])
            ids = sorted({self._saved_id(p) for p in people} - {""})
            videos.append({"video": job.code, "name": job.title or job.filename, "location": job.location or "none",
                           "uploaded": job.created.replace("T", " ")[:16], "people": len(people),
                           "with_eyes": sum(1 for p in people if p["captures"]), "ids": ids})
        edge = lambda j: {"video": j.code, "uploaded": j.created.replace("T", " ")[:16]} if j else None
        return {"total": len(done), "oldest": edge(by_age[0] if by_age else None),
                "newest": edge(by_age[-1] if by_age else None), "videos_newest_first": videos}

    def video_people(self, video: str = "this") -> dict:
        job = self._job(video)
        out = []
        for p in job.result["people"]:
            px = eye_px(p)
            out.append({"person": pid(p["person"]), "id": self._saved_id(p), "saved_here": bool(p["subject"]),
                        "in_view_s": [p["first_s"], p["last_s"]], "eye_pictures": len(p["captures"]),
                        "largest_iris_px": round(px, 1), "big_enough_to_decide": self._decidable(px),
                        "status": p["status"]})
        return {"video": job.code, "name": job.title or job.filename, "location": job.location or "none",
                "people": out}

    def get_identity(self, video: str = "this", person: str = "this") -> dict:
        job = self._job(video)
        p = self.engine.match(job.id, self._person(job, person)["person"])
        m = p["match"]
        self.cards.append(self._person_card(job, p))
        return {"video": job.code, "person": pid(p["person"]), "saved_as": p["subject"] or None,
                "recognized_as": m["best"] or None, "best_score": m["score"], "match_line": m["match_line"],
                "same_person": m["matched"], "can_decide": m.get("decidable", True),
                "iris_px": m.get("iris_px"), "needed_px": m.get("decide_px"), "saved_people_checked": m["saved"],
                "closest": [{"id": t["subject"], "score": t["score"], "can_decide": t.get("decidable", True),
                             "iris_px": t.get("iris_px")} for t in m["top"][:3]]}

    def search_everywhere(self, video: str = "this", person: str = "this") -> dict:
        job = self._job(video)
        p = self._person(job, person)
        found = self.engine.search_all(job.id, p["person"], MAX_HITS)
        hits = [{"video": h["code"], "person": pid(h["person"]), "id": h["subject"] or None, "location": h["location"] or "none",
                 "score": h["score"], "above_line": h["score"] >= found["match_line"],
                 "can_decide": h.get("decidable", True)} for h in found["hits"]]
        return {"video": job.code, "person": pid(p["person"]), "people_checked": found["checked"],
                "match_line": found["match_line"], "closest": hits}

    def compare_people(self, video_a: str, person_a: str, video_b: str, person_b: str) -> dict:
        ja, jb = self._job(video_a), self._job(video_b)
        pa, pb = self._person(ja, person_a), self._person(jb, person_b)
        c = self.engine.compare((ja.id, pa["person"]), (jb.id, pb["person"]))
        verdict = ("not enough eye detail" if not c.get("decidable", True)
                   else "same person" if c["matched"] else "different people")
        self.cards.append({"type": "compare", "a": self._person_card(ja, pa), "b": self._person_card(jb, pb),
                           "score": c["score"], "verdict": verdict})
        return {"a": f"{ja.code} {pid(pa['person'])}", "b": f"{jb.code} {pid(pb['person'])}", "score": c["score"],
                "match_line": c["match_line"], "verdict": verdict,
                "eye_scores": {s: v["score"] for s, v in c["sides"].items()},
                "iris_px": c.get("iris_px"), "needed_px": c.get("decide_px")}

    def get_iris_quality(self, video: str = "this", person: str = "this") -> dict:
        job = self._job(video)
        p = self._person(job, person)
        eyes = {}
        for side in SIDES:
            c = self._eye(p, side)
            eyes[side] = None if c is None else {
                "iris_px": c.get("iris_px"), "sharpness": c.get("sharpness"), "grade": c["grade"], "at_s": c["t"]}
        px = eye_px(p)
        self.cards.append(self._person_card(job, p))
        return {"video": job.code, "person": pid(p["person"]), "eye_pictures": len(p["captures"]), "best": eyes,
                "largest_iris_px": round(px, 1), "needed_px": self.engine.decide_px,
                "big_enough_to_decide": self._decidable(px)}

    def look_at_eye(self, video: str = "this", person: str = "this", side: str = "right") -> dict:
        job = self._job(video)
        p = self._person(job, person)
        side = "left" if "left" in str(side).lower() else "right"
        c = self._eye(p, side)
        if c is None:
            raise LookupError(f"{job.code} {pid(p['person'])} has no {side} eye picture")
        path = self._media_path(c["image"])
        reply = self.client.chat([{"role": "user", "content": LOOK_PROMPT,
                                   "images": [base64.b64encode(path.read_bytes()).decode()]}])
        self.cards.append({"type": "eye", "video": job.code, "person": p["person"], "side": side,
                           "image": c["image"], "iris": c["iris"], "iris_px": c.get("iris_px")})
        return {"video": job.code, "person": pid(p["person"]), "side": side, "iris_px": c.get("iris_px"),
                "what_is_visible": reply["message"]["content"].strip()}

    def find_id(self, subject: str) -> dict:
        subject = str(subject).strip().upper()
        entries = [e for e in self.store.load_gallery().entries if e["name"] == subject]
        if not entries:
            raise LookupError(f"No saved ID {subject}")
        source = None
        for e in entries:
            job_id, person = parse_source(e["source"])
            job = self.engine.jobs.get(job_id)
            if job is not None and job.result is not None and person is not None:
                source = (job, next((p for p in job.result["people"] if p["person"] == person), None))
                break
        if source and source[1]:
            self.cards.append(self._person_card(*source))
        seen = [{"video": s["code"], "person": pid(s["person"]), "location": s["location"] or "none",
                 "date": s["created"][:10], "how": "saved here" if s["saved"] else "matched", "score": s["score"]}
                for s in self.engine.seen(subject)]
        return {"id": subject, "saved_from": f"{source[0].code} {pid(source[1]['person'])}" if source and source[1]
                else "saved video was deleted", "times_seen": len(seen), "seen": seen}

    def summarize_video(self, video: str = "this") -> dict:
        job = self._job(video)
        people = sorted(job.result["people"], key=lambda p: p["first_s"])
        timeline = [{"person": pid(p["person"]), "enters_s": p["first_s"], "leaves_s": p["last_s"],
                     "in_view_s": round(p["last_s"] - p["first_s"], 1), "eye_pictures": len(p["captures"]),
                     "largest_iris_px": round(eye_px(p), 1), "id": self._saved_id(p) or None,
                     "saved_here": bool(p["subject"])} for p in people]
        usable = [t for t in timeline if t["eye_pictures"]]
        most = max((len(e["people"]) for e in job.events if e.get("type") == "frame"), default=0)
        out = {"video": job.code, "name": job.title or job.filename, "location": job.location or "none",
               "length_s": round(self._duration(job), 1), "people_tracked": len(timeline),
               "with_usable_eyes": len(usable), "with_saved_id": sum(1 for t in timeline if t["id"]),
               "big_enough_to_decide": sum(1 for t in usable if t["largest_iris_px"] >= self.engine.decide_px),
               "most_at_once": most, "timeline": timeline}
        if len(timeline) > max(most * 2, most + SPLIT_SLACK):
            out["note"] = (f"{len(timeline)} tracks but never more than {most} people in view at once, so some "
                           "people were likely split into several tracks.")
        return out

    def show_frame(self, video: str = "this", time: str = "now") -> dict:
        """The boxed frame at a time, without asking the model; for the app's tool buttons."""
        job = self._job(video)
        t = self._time(job, time)
        _, boxes, _ = self._frame(job, t)
        return {"video": job.code, "time": stamp(t), "people_boxed": [pid(b["id"]) for b in boxes]}

    def look_at_frame(self, video: str = "this", time: str = "now", question: str = "") -> dict:
        job = self._job(video)
        t = self._time(job, time)
        jpeg, boxes, _ = self._frame(job, t)
        ask = (question or "Describe what is happening in this frame.").strip()
        prompt = (f"This is one frame from a video at {stamp(t)}. Tracked people are boxed and labeled like P01. "
                  f"Answer briefly and only from what you can see: {ask}")
        reply = self.client.chat([{"role": "user", "content": prompt, "images": [base64.b64encode(jpeg).decode()]}])
        return {"video": job.code, "time": stamp(t), "people_boxed": [pid(b["id"]) for b in boxes],
                "what_is_visible": reply["message"]["content"].strip()}

    def take_picture(self, video: str = "this", time: str = "now", person: str = "this", side: str = "best") -> dict:
        job = self._job(video)
        asked = self._time(job, time)
        named = bool(re.sub(r"\D", "", str(person)))
        p, swapped = None, ""
        try:
            p = self._person(job, person)
        except LookupError:
            if named:
                raise
        if not named:
            here = self._boxes_at(job, asked)
            if here and (p is None or all(b["id"] != p["person"] for b in here)):
                biggest = max(here, key=_area)
                if p is not None:
                    swapped = f"{pid(p['person'])} is not in view at {stamp(asked)}; took {pid(biggest['id'])}, who is"
                p = self._person(job, pid(biggest["id"]))
        if p is None:
            raise LookupError(f"No one is in view in {job.code} at {stamp(asked)}; give a person like P01")
        t = self._in_view(job, p["person"], asked)
        pick = str(side).strip().lower()
        shot = take(self.engine, job, p["person"], t, pick if pick in ("right", "left") else "")
        self.cards.append({"type": "enhance", "job": job.id, "video": job.code, "person": p["person"], **shot})
        if job.id == self.open_job:
            self.actions.append({"type": "seek", "t": shot["t"], "person": p["person"]})
        out = {"video": job.code, "person": pid(p["person"]), "time": stamp(t), "eye_found": shot["eye_found"],
               "eye": shot["side"], "iris_px": shot["iris_px"], "needed_px": shot["needed_px"],
               "big_enough_to_decide": shot["big_enough"], "sharpness": shot["sharpness"], "quality": shot["grade"],
               "iris_found": shot["iris_found"], "usable_by_processing": shot["usable"],
               "why_not_usable": shot["reason"] or None, "quality_problems": shot["problems"]}
        if swapped:
            out["note"] = swapped
        elif abs(t - asked) > 0.05:
            out["note"] = (f"{pid(p['person'])} was not in view at {stamp(asked)}; the picture was taken at the "
                           f"nearest moment in view, {stamp(t)}")
        return out

    def open_video(self, video: str) -> dict:
        job = self._job(video)
        self.actions.append({"type": "open", "job": job.id})
        self.open_job = job.id
        return {"opened": job.code, "name": job.title or job.filename, "location": job.location or "none",
                "length_s": round(self._duration(job), 1), "people": len(job.result["people"])}

    def play_video(self, video: str = "this", state: str = "play") -> dict:
        job = self._open(video)
        playing = "pause" not in str(state).lower() and "stop" not in str(state).lower()
        self.actions.append({"type": "play", "on": playing})
        return {"video": job.code, "now": "playing" if playing else "paused"}

    def set_speed(self, video: str = "this", speed: str = "1") -> dict:
        job = self._open(video)
        try:
            rate = float(str(speed).lower().replace("x", "").strip())
        except ValueError:
            raise ValueError(f"Can't read the speed {speed}; use a number like 0.5") from None
        rate = round(min(MAX_SPEED, max(MIN_SPEED, rate)), 2)
        self.actions.append({"type": "speed", "rate": rate})
        return {"video": job.code, "speed": rate}

    def jump_to(self, video: str = "this", time: str = "now", person: str = "none") -> dict:
        job = self._open(video)
        t = self._time(job, time)
        here = [b["id"] for b in self._boxes_at(job, t)]
        chosen = None if _word(person) in ("", "none", "no") else self._person(job, person)["person"]
        out = {"video": job.code, "moved_to": stamp(t)}
        if chosen is not None and here and chosen not in here:
            out["note"] = f"{pid(chosen)} is not in view at {stamp(t)}, so no one was selected"
            chosen = None
        self.actions.append({"type": "seek", "t": round(t, 2), "person": chosen})
        out.update(selected=pid(chosen) if chosen else None, people_in_view=[pid(i) for i in here])
        return out

    def follow_person(self, video: str = "this", person: str = "all") -> dict:
        job = self._open(video)
        if str(person).strip().lower() in ("all", "everyone", "none", ""):
            self.actions.append({"type": "follow", "person": None})
            return {"video": job.code, "showing": "everyone"}
        saved = SAVED_ID.search(str(person).upper())
        if saved:
            p = next((x for x in job.result["people"] if self._saved_id(x) == saved.group(0)), None)
            if p is None:
                where = [f"{s['code']} {pid(s['person'])}" for s in self.engine.seen(saved.group(0))]
                raise LookupError(f"{saved.group(0)} is not in {job.code}"
                                  + (f"; it was seen in {', '.join(where)}" if where else "; it was not seen in any video"))
        else:
            p = self._person(job, person)
        self.actions.append({"type": "follow", "person": p["person"]})
        self.actions.append({"type": "seek", "t": p["first_s"], "person": p["person"]})
        return {"video": job.code, "following": pid(p["person"]), "enters_s": p["first_s"], "leaves_s": p["last_s"]}

    # Running

    def _media_path(self, url: str) -> Path:
        rel = url.removeprefix("/media/")
        path = (self.store.jobs / rel).resolve()
        if self.store.jobs.resolve() not in path.parents or not path.is_file():
            raise LookupError("Picture not found")
        return path

    def run(self, name: str, args: dict) -> dict:
        """Runs one tool by name; a bad call returns an error the model can read and fix."""
        fn = getattr(self, name, None) if name in TOOL_NAMES else None
        if fn is None:
            return {"error": f"Unknown tool {name}"}
        try:
            return fn(**{k: v for k, v in (args or {}).items() if isinstance(k, str)})
        except TypeError as err:
            return {"error": f"Wrong arguments for {name}: {err}"}
        except (LookupError, ValueError) as err:
            return {"error": str(err)}