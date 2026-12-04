"""Tools the ARGUS assistant can call. They run the same functions as the app's buttons.

Tools read results and can run matching, searching and comparing. None of them save, delete or
rename anything; saving people and deleting videos stay with the person using the app.
Each tool returns facts for the model and cards (faces, eyes, IDs) for the app to show.
"""

import base64
import re
from pathlib import Path

from backend.jobs import Engine, Job, eye_px
from backend.store import DemoStore, parse_source

SIDES = ("right", "left")
MAX_VIDEOS = 50
MAX_HITS = 5
LOOK_PROMPT = ("This is one eye cut from a video, used for iris recognition. In two or three short sentences, "
               "say whether the iris is clearly visible, whether the picture is sharp or blurry, and anything "
               "covering it such as eyelids, lashes, glasses, glare or reflections. Describe only what you see.")


def _text(name: str, description: str, **props: str) -> dict:
    """Ollama tool spec where every argument is a required string."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(props),
                       "properties": {k: {"type": "string", "description": v} for k, v in props.items()}}}}


VIDEO = "Video ID like V040"
PERSON = "Person in that video, like P01"

SPECS = [
    _text("list_videos", "All processed videos with their ID, name, location, date, people count and saved IDs found."),
    _text("video_people", "Everyone tracked in one video: person number, saved ID, time in view, eye pictures and iris size.",
          video=VIDEO),
    _text("get_identity", "Match one person against every saved ID and return the best ID, score and verdict.",
          video=VIDEO, person=PERSON),
    _text("search_everywhere", "Search every upload, saved or not, for the people closest to this person.",
          video=VIDEO, person=PERSON),
    _text("compare_people", "Compare two people eye by eye and say whether they are the same person.",
          video_a="Video ID of the first person", person_a="First person, like P01",
          video_b="Video ID of the second person", person_b="Second person, like P02"),
    _text("get_iris_quality", "Best right and left eye of a person: iris size, sharpness, quality grade, and whether "
          "the eyes are big enough to decide same or different.", video=VIDEO, person=PERSON),
    _text("look_at_eye", "Look at the actual best eye picture of a person and describe what is visible.",
          video=VIDEO, person=PERSON, side="right or left"),
    _text("find_id", "Where a saved ID like ARG-7K2M-4QX9TB was saved and seen, with its saved face and eyes.",
          subject="Saved ID like ARG-7K2M-4QX9TB"),
]


def pid(n: int) -> str:
    return f"P{n:02d}"


class Tools:
    def __init__(self, engine: Engine, store: DemoStore, client):
        self.engine, self.store, self.client = engine, store, client
        self.cards: list[dict] = []

    # Lookups

    def _job(self, video: str) -> Job:
        ref = str(video).strip()
        for job in self.engine.jobs.values():
            if job.result is not None and ref.lower() in (job.id.lower(), job.code.lower()):
                return job
        raise LookupError(f"No finished video {ref}; use an ID like V040")

    def _person(self, job: Job, person: str) -> dict:
        digits = re.sub(r"\D", "", str(person))
        if not digits:
            raise LookupError(f"Can't read person {person}; use a number like P01")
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

    # Tools

    def list_videos(self) -> dict:
        names_found = []
        for job in sorted(self.engine.jobs.values(), key=lambda j: j.created, reverse=True)[:MAX_VIDEOS]:
            people = (job.result or {}).get("people", [])
            ids = sorted({self._saved_id(p) for p in people} - {""})
            names_found.append({"video": job.code, "name": job.title or job.filename, "location": job.location or "none",
                                "date": job.created[:10], "status": job.status, "people": len(people),
                                "with_eyes": sum(1 for p in people if p["captures"]), "ids": ids})
        return {"videos": names_found, "total": len(self.engine.jobs)}

    def video_people(self, video: str) -> dict:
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

    def get_identity(self, video: str, person: str) -> dict:
        job = self._job(video)
        p = self.engine.match(job.id, self._person(job, person)["person"])
        m = p["match"]
        self.cards.append(self._person_card(job, p))
        return {"video": job.code, "person": pid(p["person"]), "saved_as": p["subject"] or None,
                "recognized_as": m["best"] or None, "best_score": m["score"], "match_line": m["match_line"],
                "same_person": m["matched"], "big_enough_to_decide": m.get("decidable", True),
                "iris_px": m.get("iris_px"), "needed_px": m.get("decide_px"), "saved_people_checked": m["saved"],
                "closest": [{"id": t["subject"], "score": t["score"], "big_enough_to_decide": t.get("decidable", True)}
                            for t in m["top"][:3]]}

    def search_everywhere(self, video: str, person: str) -> dict:
        job = self._job(video)
        p = self._person(job, person)
        found = self.engine.search_all(job.id, p["person"], MAX_HITS)
        hits = [{"video": h["code"], "person": pid(h["person"]), "id": h["subject"] or None, "location": h["location"] or "none",
                 "score": h["score"], "above_line": h["score"] >= found["match_line"],
                 "big_enough_to_decide": h.get("decidable", True)} for h in found["hits"]]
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

    def get_iris_quality(self, video: str, person: str) -> dict:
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

    def look_at_eye(self, video: str, person: str, side: str) -> dict:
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

    # Running

    def _media_path(self, url: str) -> Path:
        rel = url.removeprefix("/media/")
        path = (self.store.jobs / rel).resolve()
        if self.store.jobs.resolve() not in path.parents or not path.is_file():
            raise LookupError("Picture not found")
        return path

    def run(self, name: str, args: dict) -> dict:
        """Runs one tool by name; a bad call returns an error the model can read and fix."""
        fn = getattr(self, name, None) if any(s["function"]["name"] == name for s in SPECS) else None
        if fn is None:
            return {"error": f"Unknown tool {name}"}
        try:
            return fn(**{k: v for k, v in (args or {}).items() if isinstance(k, str)})
        except TypeError as err:
            return {"error": f"Wrong arguments for {name}: {err}"}
        except (LookupError, ValueError) as err:
            return {"error": str(err)}