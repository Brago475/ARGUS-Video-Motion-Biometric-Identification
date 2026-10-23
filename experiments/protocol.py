"""Enrollment roles, score matrices, and verification metrics shared by the experiments.

Same protocol as training/evaluate.py: each subject is enrolled from its earliest
video, every other video is a probe, and eyes are fused by averaging.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from training.evaluate import VIDEO_KEY, equal_error_rate, match_scores, rank_hits, video_templates


def _video_keys(df: pd.DataFrame) -> pd.Series:
    return df[VIDEO_KEY].astype(str).agg("|".join, axis=1)


def assign_roles(df: pd.DataFrame) -> np.ndarray:
    """'enroll' for each subject's earliest video, 'probe' for every other video."""
    videos = df[VIDEO_KEY].drop_duplicates().sort_values(["subject_id", "session", "video_id"])
    enroll_keys = set(_video_keys(videos.groupby("subject_id").head(1)))
    return np.where(_video_keys(df).isin(enroll_keys), "enroll", "probe")


def scopes(df: pd.DataFrame):
    """All datasets together, then each dataset alone."""
    yield "all", np.ones(len(df), dtype=bool)
    for name in sorted(df["dataset"].unique()):
        yield name, (df["dataset"] == name).to_numpy()


@dataclass
class Scores:
    fused: np.ndarray        # probe videos x enrolled subjects, NaN where no eye is shared
    true_col: np.ndarray
    probes: pd.DataFrame
    gallery: pd.DataFrame

    def split(self) -> tuple[np.ndarray, np.ndarray]:
        """Genuine and impostor scores, without NaN."""
        valid = ~np.isnan(self.fused)
        is_true = np.zeros_like(valid)
        is_true[np.arange(len(self.fused)), self.true_col] = True
        return self.fused[is_true & valid], self.fused[~is_true & valid]


def score(gallery_df, gallery_emb, probe_df, probe_emb) -> Scores:
    g_videos, g_mats, g_masks = video_templates(gallery_df, gallery_emb)
    p_videos, p_mats, p_masks = video_templates(probe_df, probe_emb)
    col = {sid: j for j, sid in enumerate(g_videos["subject_id"])}
    keep = p_videos["subject_id"].isin(col).to_numpy()
    p_videos = p_videos[keep].reset_index(drop=True)
    p_mats = {s: m[keep] for s, m in p_mats.items()}
    p_masks = {s: m[keep] for s, m in p_masks.items()}
    fused, _ = match_scores(p_mats, p_masks, g_mats, g_masks)
    return Scores(fused, p_videos["subject_id"].map(col).to_numpy(), p_videos, g_videos)


def tar_at_far(genuine: np.ndarray, impostor: np.ndarray, far: float):
    """True accept rate at the threshold where at most `far` of impostor scores are accepted."""
    if len(genuine) == 0 or len(impostor) == 0:
        return None, None
    ranked = np.sort(impostor)[::-1]
    k = int(np.floor(far * len(ranked)))
    threshold = ranked[k] if k < len(ranked) else -np.inf
    return float(np.mean(genuine > threshold)), float(threshold)


def roc_points(genuine: np.ndarray, impostor: np.ndarray, n: int = 200) -> list[dict]:
    """ROC and DET points (FAR, TAR, FRR) on a log-spaced FAR grid."""
    if len(genuine) == 0 or len(impostor) == 0:
        return []
    lowest = max(1.0 / len(impostor), 1e-6)
    points = []
    for target in np.logspace(np.log10(lowest), 0, n):
        tar, threshold = tar_at_far(genuine, impostor, target)
        far = float(np.mean(impostor > threshold))
        points.append({"far": far, "tar": tar, "frr": 1.0 - tar, "threshold": threshold})
    return points


def far_key(far: float) -> str:
    return f"tar_at_far_{far * 100:g}pct"


def summarize(s: Scores, far_targets, threshold=None, min_impostors: int = 10, ranks=(1, 5)) -> dict:
    genuine, impostor = s.split()
    out = {"subjects": len(s.gallery), "probes": len(s.probes),
           "genuine_scores": len(genuine), "impostor_scores": len(impostor)}
    if len(s.gallery) < 2 or len(s.probes) == 0:
        return out
    out.update({f"rank{k}": v for k, v in rank_hits(s.fused, s.true_col, ranks).items()})
    out["eer"], out["eer_threshold"] = equal_error_rate(genuine, impostor)
    for far in far_targets:
        key = far_key(far)
        out[key], _ = tar_at_far(genuine, impostor, far)
        out[f"{key}_reliable"] = len(impostor) * far >= min_impostors
    if threshold is not None:
        out["tar_at_threshold"] = float(np.mean(genuine >= threshold))
        out["far_at_threshold"] = float(np.mean(impostor >= threshold))
    return out