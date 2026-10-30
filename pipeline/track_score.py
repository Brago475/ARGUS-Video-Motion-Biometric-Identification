"""Scores person tracks against eye-level ground truth.

A ground-truth person is matched to a track on a frame when both eyes fall inside
the track's box. Each person and each track is matched at most once per frame,
preferring the tightest box.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

NO_MATCH = 1e12


def _inside(box, x, y) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def match_frame(people: pd.DataFrame, tracks: pd.DataFrame) -> list[tuple[str, float]]:
    """Returns (person, track_id or NaN) for every person in the frame."""
    if tracks.empty:
        return [(p, np.nan) for p in people["person"]]
    boxes = tracks[["x1", "y1", "x2", "y2"]].to_numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    cost = np.full((len(people), len(tracks)), NO_MATCH)
    for i, p in enumerate(people.itertuples()):
        for j, box in enumerate(boxes):
            if _inside(box, p.left_x, p.left_y) and _inside(box, p.right_x, p.right_y):
                cost[i, j] = areas[j]
    rows, cols = linear_sum_assignment(cost)
    chosen = {r: c for r, c in zip(rows, cols) if cost[r, c] < NO_MATCH}
    ids = tracks["id"].to_numpy()
    return [(p, float(ids[chosen[i]]) if i in chosen else np.nan)
            for i, p in enumerate(people["person"])]


def score_sequence(gt: pd.DataFrame, tracks: pd.DataFrame, analyzed: set[int]):
    """Returns (summary, per-person table, per-frame matches) over the analyzed frames."""
    gt = gt[gt["frame"].isin(analyzed)]
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    empty = tracks.iloc[0:0]

    rows = []
    for frame, people in gt.groupby("frame"):
        for person, track_id in match_frame(people, by_frame.get(frame, empty)):
            rows.append({"frame": frame, "person": person, "track_id": track_id})
    matches = pd.DataFrame(rows, columns=["frame", "person", "track_id"])
    found = matches.dropna(subset=["track_id"])

    people_rows = []
    for person, m in matches.groupby("person"):
        ids = m.dropna(subset=["track_id"]).sort_values("frame")["track_id"].astype(int).tolist()
        people_rows.append({
            "person": person, "face_frames": len(m), "covered_frames": len(ids),
            "track_ids": " ".join(str(i) for i in dict.fromkeys(ids)),
            "id_switches": sum(a != b for a, b in zip(ids, ids[1:])),
        })
    people = pd.DataFrame(people_rows)

    per_track = found.groupby("track_id")["person"]
    majority = per_track.agg(lambda s: s.value_counts().iloc[0]).sum() if len(found) else 0
    found_people = people[people["covered_frames"] > 0] if len(people) else people

    summary = {
        "people_in_ground_truth": int(matches["person"].nunique()),
        "people_found": int(len(found_people)),
        "coverage": round(len(found) / len(matches), 4) if len(matches) else 0.0,
        "id_switches": int(people["id_switches"].sum()) if len(people) else 0,
        "people_with_one_id": int((found_people["track_ids"].str.split().str.len() == 1).sum()),
        "tracks_total": int(tracks["id"].nunique()) if len(tracks) else 0,
        "tracks_matched": int(found["track_id"].nunique()),
        "tracks_on_two_people": int((per_track.nunique() > 1).sum()) if len(found) else 0,
        "track_purity": round(majority / len(found), 4) if len(found) else 0.0,
    }
    return summary, people, matches