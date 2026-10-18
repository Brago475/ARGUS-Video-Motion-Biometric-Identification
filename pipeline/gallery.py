"""Enrolled people and their eye templates, stored in one .npz file.

A person can be enrolled more than once (one entry per enrollment video); a
probe's score for a person is the best score over that person's entries.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Match:
    name: str
    score: float      # fused score: mean over eyes present in both
    sides: dict       # score per eye


class Gallery:
    def __init__(self):
        self.entries: list[dict] = []   # {"name", "source", "templates": {side: vector}}

    @classmethod
    def load(cls, path) -> "Gallery":
        gallery = cls()
        path = Path(path).expanduser()
        if not path.exists():
            return gallery
        data = np.load(path, allow_pickle=False)
        for i, item in enumerate(json.loads(str(data["index"]))):
            templates = {side: data[f"{i}_{side}"] for side in item["sides"]}
            gallery.entries.append({"name": item["name"], "source": item["source"], "templates": templates})
        return gallery

    def save(self, path):
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        index, arrays = [], {}
        for i, entry in enumerate(self.entries):
            index.append({"name": entry["name"], "source": entry["source"], "sides": sorted(entry["templates"])})
            for side, vec in entry["templates"].items():
                arrays[f"{i}_{side}"] = np.asarray(vec, dtype=np.float32)
        np.savez(path, index=np.array(json.dumps(index)), **arrays)

    @property
    def names(self) -> list[str]:
        return sorted({e["name"] for e in self.entries})

    def enroll(self, name: str, templates: dict, source: str = ""):
        if not templates:
            raise ValueError("No eye templates to enroll")
        self.entries.append({"name": name, "source": source,
                             "templates": {s: np.asarray(v, dtype=np.float32) for s, v in templates.items()}})

    def remove(self, name: str) -> int:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e["name"] != name]
        return before - len(self.entries)

    def match(self, templates: dict, top_k: int | None = 5) -> list[Match]:
        """Best score per enrolled person, highest first."""
        best: dict[str, Match] = {}
        for entry in self.entries:
            sides = {side: float(np.dot(vec, entry["templates"][side]))
                     for side, vec in templates.items() if side in entry["templates"]}
            if not sides:
                continue
            score = float(np.mean(list(sides.values())))
            if entry["name"] not in best or score > best[entry["name"]].score:
                best[entry["name"]] = Match(entry["name"], score, sides)
        ranked = sorted(best.values(), key=lambda m: m.score, reverse=True)
        return ranked if top_k is None else ranked[:top_k]