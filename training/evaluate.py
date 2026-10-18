"""Video-to-video identification metrics.

Each video gives one template per eye: the mean embedding of its captures. Each
subject is enrolled from one video (earliest session, then first by name), and
every other video of that subject is a probe matched against all enrolled
subjects. Eyes are fused by averaging the similarities of eyes present in both.
"""

import cv2
import numpy as np
import pandas as pd

SIDES = ("right", "left")
VIDEO_KEY = ["dataset", "subject_id", "video_id", "session"]


def embed_captures(encoder, paths: list[str], chunk: int = 1024) -> np.ndarray:
    out = []
    for i in range(0, len(paths), chunk):
        out.append(encoder.embed([cv2.imread(p) for p in paths[i:i + chunk]]))
    return np.concatenate(out)


def video_templates(df: pd.DataFrame, emb: np.ndarray):
    """Return one row per video plus per-eye template matrices and presence masks."""
    df = df.reset_index(drop=True)
    dim = emb.shape[1]
    rows, mats, masks = [], {s: [] for s in SIDES}, {s: [] for s in SIDES}
    for key, group in df.groupby(VIDEO_KEY, sort=True):
        rows.append(dict(zip(VIDEO_KEY, key)))
        for side in SIDES:
            idx = group.index[group["side"] == side]
            if len(idx):
                v = emb[idx].mean(axis=0)
                mats[side].append(v / (np.linalg.norm(v) + 1e-12))
                masks[side].append(True)
            else:
                mats[side].append(np.zeros(dim, dtype=np.float32))
                masks[side].append(False)
    videos = pd.DataFrame(rows)
    return videos, {s: np.stack(mats[s]) for s in SIDES}, {s: np.array(masks[s]) for s in SIDES}


def match_scores(probe_mats, probe_masks, gallery_mats, gallery_masks):
    """Fused and per-eye cosine scores; NaN where no eye is shared."""
    total = count = 0
    per_side = {}
    for side in SIDES:
        sim = probe_mats[side] @ gallery_mats[side].T
        valid = probe_masks[side][:, None] & gallery_masks[side][None, :]
        per_side[side] = np.where(valid, sim, np.nan)
        total = total + np.where(valid, sim, 0.0)
        count = count + valid
    fused = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return fused, per_side


def rank_hits(scores: np.ndarray, true_col: np.ndarray, ranks) -> dict:
    s = np.where(np.isnan(scores), -np.inf, scores)
    true = s[np.arange(len(s)), true_col]
    usable = np.isfinite(true)
    if not usable.any():
        return {k: None for k in ranks}
    better = (s > true[:, None]).sum(axis=1)
    return {k: float(np.mean(better[usable] < k)) for k in ranks}


def equal_error_rate(genuine: np.ndarray, impostor: np.ndarray):
    """Return (EER, threshold) where false accepts equal false rejects."""
    if len(genuine) == 0 or len(impostor) == 0:
        return None, None
    g, i = np.sort(genuine), np.sort(impostor)
    thresholds = np.unique(np.concatenate([g, i]))
    frr = np.searchsorted(g, thresholds, side="left") / len(g)
    far = 1.0 - np.searchsorted(i, thresholds, side="left") / len(i)
    k = int(np.argmin(np.abs(far - frr)))
    return float((far[k] + frr[k]) / 2), float(thresholds[k])


def _evaluate_scope(videos: pd.DataFrame, mats, masks, ranks) -> dict:
    videos = videos.sort_values(["subject_id", "session", "video_id"])
    enroll = videos.groupby("subject_id").head(1)
    probes = videos.drop(enroll.index)
    out = {"subjects": len(enroll), "probes": len(probes)}
    if len(enroll) < 2 or probes.empty:
        return out

    col = {sid: j for j, sid in enumerate(enroll["subject_id"])}
    true_col = probes["subject_id"].map(col).to_numpy()
    p_idx, g_idx = probes.index.to_numpy(), enroll.index.to_numpy()
    fused, per_side = match_scores(
        {s: mats[s][p_idx] for s in SIDES}, {s: masks[s][p_idx] for s in SIDES},
        {s: mats[s][g_idx] for s in SIDES}, {s: masks[s][g_idx] for s in SIDES},
    )

    hits = rank_hits(fused, true_col, ranks)
    out.update({f"rank{k}": v for k, v in hits.items()})
    for side in SIDES:
        out[f"rank1_{side}"] = rank_hits(per_side[side], true_col, [1])[1]

    is_true = np.zeros_like(fused, dtype=bool)
    is_true[np.arange(len(fused)), true_col] = True
    genuine = fused[is_true]
    impostor = fused[~is_true]
    out["eer"], out["threshold"] = equal_error_rate(genuine[~np.isnan(genuine)],
                                                    impostor[~np.isnan(impostor)])

    enroll_session = enroll.set_index("subject_id")["session"]
    cross = probes["session"].to_numpy() != probes["subject_id"].map(enroll_session).to_numpy()
    if cross.any():
        out["cross_session_probes"] = int(cross.sum())
        out["rank1_cross_session"] = rank_hits(fused[cross], true_col[cross], [1])[1]
    return out


def evaluate(df: pd.DataFrame, emb: np.ndarray, ranks=(1, 5)) -> dict:
    """Metrics for all datasets together and for each dataset alone."""
    videos, mats, masks = video_templates(df, emb)
    results = {"all": _evaluate_scope(videos, mats, masks, ranks)}
    for name in sorted(videos["dataset"].unique()):
        results[name] = _evaluate_scope(videos[videos["dataset"] == name], mats, masks, ranks)
    return results


def format_results(title: str, metrics: dict) -> str:
    def pct(v):
        return f"{100 * v:6.2f}" if isinstance(v, float) else "     -"

    lines = [title, f"  {'scope':<10}{'subjects':>9}{'probes':>8}  {'rank1':>6}  {'rank5':>6}  "
                    f"{'right':>6}  {'left':>6}  {'eer':>6}  {'x-sess r1':>9}"]
    for scope, m in metrics.items():
        lines.append(f"  {scope:<10}{m.get('subjects', 0):>9}{m.get('probes', 0):>8}  "
                     f"{pct(m.get('rank1'))}  {pct(m.get('rank5'))}  {pct(m.get('rank1_right'))}  "
                     f"{pct(m.get('rank1_left'))}  {pct(m.get('eer'))}  {pct(m.get('rank1_cross_session')):>9}")
    return "\n".join(lines)