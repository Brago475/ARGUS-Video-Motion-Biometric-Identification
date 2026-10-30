"""Reads ChokePoint tracking, eye capture, demo, and matching results, and iris input stats, into report tables."""

import json
from pathlib import Path

import pandas as pd

from reporting.data import pct


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def tracking_scores(tracking_root: Path) -> pd.DataFrame:
    """One row per sequence scored against ChokePoint ground truth."""
    rows = []
    for path in sorted(tracking_root.glob("*/score.json")):
        s, run = _json(path), _json(path.parent / "summary.json") or {}
        ms = run.get("detect_ms_per_frame_median")
        rows.append({
            "Sequence": s["sequence"], "Seconds": round(s["seconds_analyzed"]),
            "People with a visible face": s["people_in_ground_truth"], "People found": s["people_found"],
            "Face frames with a track (%)": pct(s["coverage"]), "ID switches": s["id_switches"],
            "People who kept one ID": s["people_with_one_id"],
            "Track frames on the right person (%)": pct(s["track_purity"]),
            "YOLOX ms per frame": None if ms is None else round(ms),
        })
    return pd.DataFrame(rows)


def capture_table(captures_root: Path) -> pd.DataFrame:
    """One row per sequence with eye captures per tracked person."""
    rows = []
    for path in sorted(captures_root.glob("*/tracks.csv")):
        tracks = pd.read_csv(path, dtype={"person": str})
        manifest = path.parent / "manifest.csv"
        caps = pd.read_csv(manifest) if manifest.exists() else pd.DataFrame()
        labeled = tracks[tracks["person"].notna() & (tracks["person"] != "")]
        rows.append({
            "Sequence": path.parent.name, "Tracks": len(tracks),
            "Real people tracked": labeled["person"].nunique(),
            "Real people with captures": labeled[labeled["captures"] > 0]["person"].nunique(),
            "Captures": len(caps),
            "High grade": int((caps["grade"] == "high").sum()) if len(caps) else 0,
            "Eyes needing fallback": int(tracks["fallback_eyes"].sum()),
            "Median iris in captures (px)": round(float(caps["iris_diameter_px"].median()), 1) if len(caps) else None,
        })
    return pd.DataFrame(rows)


def match_summary(matching_root: Path) -> pd.DataFrame:
    """One row per location pair from match_locations."""
    rows = []
    for path in sorted(matching_root.glob("*/summary.json")):
        s = _json(path)
        n = s["people_location1"]
        rows.append({
            "Location 1": s["location1"], "Location 2": s["location2"],
            "People at location 1": n, "People searched for": s["evaluated_pairs"],
            "Chance Rank-1 (%)": pct(1 / n) if n else None,
            "Rank-1 raw (%)": pct(s["rank1_raw"]), "Rank-1 adjusted (%)": pct(s["rank1"]),
            "Rank-5 adjusted (%)": pct(s["rank5"]),
            "Accepted, right person": s["accepted_correct"], "Accepted, wrong person": s["accepted_wrong"],
            "Same person missed": s["missed_same_person"],
        })
    return pd.DataFrame(rows)


def match_table(pair_dir: Path) -> pd.DataFrame:
    """Every person at location 2 with their subject ID and best match at location 1."""
    m = pd.read_csv(pair_dir / "matches.csv",
                    dtype={"true_person_location1": str, "true_person_location2": str})
    m = m.fillna({"true_person_location1": "-", "true_person_location2": "-"})
    cols = {
        "subject_id": "Subject ID", "location1_track": "Location 1 track",
        "location1_seen_s": "Seen at location 1 (s)", "location2_track": "Location 2 track",
        "location2_seen_s": "Seen at location 2 (s)", "score": "Score", "adjusted": "Adjusted score",
        "decision": "Decision", "true_person_location1": "True person, location 1",
        "true_person_location2": "True person, location 2", "best_is_correct": "Right person",
        "true_rank": "Rank of the right person",
    }
    out = m[list(cols)].rename(columns=cols)
    out["Right person"] = out["Right person"].map({True: "yes", False: "no"})
    return out


def demo_people(demo_dir: Path):
    """The ChokePoint demo's result per person."""
    r = _json(demo_dir / "result.json")
    rows = []
    for p in r["people"]:
        match = p.get("match")
        rows.append({
            "Person": p["label"], "Captures": p["captures"], "Grades": ", ".join(p["grades"]),
            "Iris visible in the map (%)": pct(p["coverage"]),
            "At the other location": match["text"] if match else "nobody there was matched to this person",
            "Right person": ("yes" if match["correct"] else "no") if match else "-",
        })
    return r, pd.DataFrame(rows)


def iris_input_table(captures_root: Path, names: list[str]) -> pd.DataFrame:
    """At-UNet results on each dataset's captures, from build_iris_inputs."""
    rows = []
    for name in names:
        path = captures_root / name / "iris_inputs.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        rows.append({
            "Dataset": name, "Captures": len(df),
            "No iris found (%)": pct(float((df["mask_share"] == 0).mean())),
            "Iris map visible, median (%)": pct(float(df["map_coverage"].median())),
            "Iris map visible, 10th percentile (%)": pct(float(df["map_coverage"].quantile(0.1))),
        })
    return pd.DataFrame(rows)