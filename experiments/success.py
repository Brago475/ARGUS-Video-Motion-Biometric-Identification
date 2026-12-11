"""Success score math: per-probe ranks and scores against each enrolled subject, headline metrics,
subject-level bootstrap confidence intervals, CMC, the coverage and accuracy trade-off across iris
sizes, and the ChokePoint funnel from saved capture and tracking summaries.

Bootstrap: subjects are drawn with replacement and every probe of a drawn subject comes along;
the enrolled gallery stays fixed.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from training.evaluate import VIDEO_KEY, equal_error_rate, match_scores, video_templates

CMC_RANKS = tuple(range(1, 11))
COVERAGE_PX = (0, 4, 6, 8, 10, 12, 15, 20, 25, 30)


def far_name(far: float) -> str:
    return f"tar_at_far_{far * 100:g}pct"


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def probe_table(scores: np.ndarray, true_col: np.ndarray) -> dict:
    """Per-probe true score, rank, top match and impostor scores; -inf marks no shared eye."""
    rows = np.arange(len(scores))
    true = scores[rows, true_col]
    impostors = scores.copy()
    impostors[rows, true_col] = -np.inf
    return {"true": true, "true_col": true_col, "usable": np.isfinite(true),
            "rank": (scores > true[:, None]).sum(axis=1) + 1,
            "top": scores.argmax(axis=1), "top_score": scores.max(axis=1), "impostors": impostors}


def subject_scores(df: pd.DataFrame, emb: np.ndarray, roles: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Scores every probe video against every enrolled subject (best enrolled video per subject)."""
    g, p = roles == "enroll", roles == "probe"
    g_videos, g_mats, g_masks = video_templates(df[g], emb[g])
    p_videos, p_mats, p_masks = video_templates(df[p], emb[p])
    fused, _ = match_scores(p_mats, p_masks, g_mats, g_masks)
    fused = np.where(np.isnan(fused), -np.inf, fused)

    subjects = sorted(g_videos["subject_id"].unique())
    col = {s: j for j, s in enumerate(subjects)}
    g_cols = g_videos["subject_id"].map(col).to_numpy()
    scores = np.full((len(p_videos), len(subjects)), -np.inf)
    for j in range(len(subjects)):
        scores[:, j] = fused[:, g_cols == j].max(axis=1)

    keep = p_videos["subject_id"].isin(col).to_numpy()
    probes = p_videos[keep].reset_index(drop=True)
    scores = scores[keep]
    if "iris_diameter_px" in df.columns:
        px = df[p].groupby(VIDEO_KEY)["iris_diameter_px"].max().rename("iris_px").reset_index()
        probes = probes.merge(px, on=VIDEO_KEY, how="left")
    else:
        probes["iris_px"] = np.nan
    return probes, probe_table(scores, probes["subject_id"].map(col).to_numpy())


def metrics(t: dict, idx: np.ndarray, fars: list[float], line: float) -> dict:
    """Rank-1, rank-5, EER, TAR at each FAR, and TAR and FAR at the match line, over the given probes."""
    idx = idx[t["usable"][idx]]
    if not len(idx):
        return {"probes": 0}
    rank = t["rank"][idx]
    genuine = t["true"][idx]
    impostor = t["impostors"][idx].ravel()
    impostor = impostor[np.isfinite(impostor)]
    out = {"probes": int(len(idx)), "rank1": float(np.mean(rank == 1)), "rank5": float(np.mean(rank <= 5))}
    if len(impostor):
        out["eer"] = equal_error_rate(genuine, impostor)[0]
        for far in fars:
            out[far_name(far)] = float(np.mean(genuine > np.quantile(impostor, 1 - far)))
        out["far_at_line"] = float(np.mean(impostor >= line))
    out["tar_at_line"] = float(np.mean(genuine >= line))
    return out


def bootstrap(t: dict, subject_of_probe: np.ndarray, fars: list[float], line: float,
              draws: int, seed: int) -> dict:
    """95% confidence interval for each metric, resampling subjects with replacement."""
    groups = [np.flatnonzero(subject_of_probe == s) for s in np.unique(subject_of_probe)]
    if len(groups) < 2 or draws <= 0:
        return {}
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(draws):
        pick = rng.integers(0, len(groups), len(groups))
        results.append(metrics(t, np.concatenate([groups[i] for i in pick]), fars, line))
    out = {}
    for key in results[0]:
        if key == "probes":
            continue
        values = [r[key] for r in results if r.get(key) is not None]
        if values:
            out[key] = (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
    return out


def cmc(t: dict, idx: np.ndarray) -> list[dict]:
    rank = t["rank"][idx[t["usable"][idx]]]
    return [{"rank": k, "identified": float(np.mean(rank <= k)) if len(rank) else None} for k in CMC_RANKS]


def coverage(t: dict, iris_px: np.ndarray, idx: np.ndarray, line: float) -> list[dict]:
    """Share of probes kept and how often they are right, for each smallest allowed iris size."""
    px = np.nan_to_num(iris_px.astype(float), nan=0.0)
    base = idx[t["usable"][idx]]
    rows = []
    for floor in COVERAGE_PX:
        kept = base[px[base] >= floor]
        n = len(kept)
        correct = t["top"][kept] == t["true_col"][kept]
        accepted = t["top_score"][kept] >= line
        rows.append({"iris_px_min": floor, "probes_kept": int(n),
                     "coverage": float(n / len(base)) if len(base) else None,
                     "rank1": float(correct.mean()) if n else None,
                     "accepted_correct": float((correct & accepted).mean()) if n else None,
                     "accepted_wrong": float((~correct & accepted).mean()) if n else None})
    return rows


def chokepoint_funnel(captures_root: Path, tracking_root: Path) -> pd.DataFrame:
    """Per ChokePoint sequence: people, tracks, tracks with a usable eye, eye pictures kept, and rejections."""
    if not captures_root.exists():
        return pd.DataFrame()
    rows = []
    for folder in sorted(p for p in captures_root.iterdir() if (p / "summary.json").exists()):
        s = read_json(folder / "summary.json")
        row = {"sequence": s.get("sequence", folder.name)}
        score = read_json(tracking_root / folder.name / "score.json")
        if score:
            row["people_in_ground_truth"] = score.get("people_in_ground_truth")
            row["people_found_by_tracking"] = score.get("people_found")
        tracks, usable = s.get("tracks") or 0, s.get("tracks_usable") or 0
        seen, rejected = s.get("eyes_seen") or 0, s.get("eyes_rejected") or 0
        row.update({"tracks": tracks, "tracks_with_usable_eye": usable,
                    "usable_track_share": usable / tracks if tracks else None,
                    "eye_pictures_kept": s.get("captures"), "eyes_seen": seen, "eyes_rejected": rejected,
                    "eye_keep_share": (seen - rejected) / seen if seen else None})
        for reason, count in (s.get("rejected_by_reason") or {}).items():
            row[f"rejected: {reason}"] = count
        rows.append(row)
    return pd.DataFrame(rows)