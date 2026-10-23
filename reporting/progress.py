"""Reads the demo, segmentation check, experiment, and tracking result files into tables for the report."""

import json
from pathlib import Path

import pandas as pd

from reporting.data import pct

EXPERIMENTS = {
    "matching": "A. Verification: TAR at FAR",
    "topk": "B. Single picture vs. Top-K",
    "quality": "C. Accuracy per quality level",
    "motion": "D. Motion levels",
    "speed": "E. Speed per stage",
}


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def to_percent(df: pd.DataFrame, columns: dict) -> pd.DataFrame:
    """Convert fraction columns to percent and rename them."""
    df = df.copy()
    for col in columns:
        if col in df:
            df[col] = df[col].map(lambda v: None if pd.isna(v) else pct(float(v)))
    return df.rename(columns=columns)


def latest(root: Path, marker: str) -> Path | None:
    runs = sorted(root.glob(f"*/{marker}"), key=lambda p: p.stat().st_mtime)
    return runs[-1].parent if runs else None


def latest_demo(demo_root: Path) -> Path | None:
    return latest(demo_root, "result.json")


def demo_tables(run_dir: Path):
    r = load_json(run_dir / "result.json")
    t = r["timing"]

    def fmt(v, digits=3):
        return "-" if v is None else f"{v:+.{digits}f}"

    summary = pd.DataFrame([
        ("Dataset", r["dataset"]),
        ("True identity", r["subject"]),
        ("Enrolled from video", r["enrolled_from"]),
        ("Tested on a different video", r["probe_video"]),
        ("People enrolled", r["gallery_size"]),
        ("Identified as", r["identified"] or "no match above the line"),
        ("Correct", "yes" if r["correct"] else "no"),
        ("Match line", f"{r['threshold']:.3f}"),
        ("Margin above the line", fmt(r["margin_above_line"])),
        ("Lead over the next closest person", fmt(r["lead_over_next"])),
        ("Video read", f"{t['read_s']:.1f} s of {t['video_s']:.1f} s"),
        ("Processing time", f"{t['processing_s']:.2f} s on CPU"),
    ], columns=["Item", "Value"])
    matches = pd.DataFrame(r["matches"]).rename(columns={"name": "Enrolled person", "score": "Similarity"})
    return r, summary, matches


def segmentation_table(check_dir: Path) -> pd.DataFrame:
    df = read_csv(check_dir / "summary.csv")
    if df.empty:
        return df
    return to_percent(df, {"empty_masks": "No iris found (%)", "circle_covered": "Iris circle filled (%)",
                           "mask_inside_circle": "Mask on the iris (%)"}).rename(columns={
        "dataset": "Dataset", "level": "Iris size level", "crops": "Captures checked",
        "median_iris_px": "Median iris (px)"})


def available(exp_root: Path) -> dict:
    return {k: v for k, v in EXPERIMENTS.items() if (exp_root / k / "results.json").exists()}


def matching_tables(exp_root: Path):
    res = load_json(exp_root / "matching" / "results.json")
    rows, unreliable = [], []
    for scope, m in res["scopes"].items():
        row = {"Scope": scope, "People": m.get("subjects"), "Probe videos": m.get("probes"),
               "Rank-1 (%)": pct(m.get("rank1")), "EER (%)": pct(m.get("eer"))}
        for far in res["far_targets"]:
            key = f"tar_at_far_{far * 100:g}pct"
            row[f"TAR at FAR {far * 100:g}% (%)"] = pct(m.get(key))
            if not m.get(f"{key}_reliable", True):
                unreliable.append(f"{scope} at FAR {far * 100:g}%")
        row["TAR at match line (%)"] = pct(m.get("tar_at_threshold"))
        row["FAR at match line (%)"] = pct(m.get("far_at_threshold"))
        rows.append(row)
    check = res.get("check_against_training_eval", {})
    consistent = all(c.get("rank1_training_eval") is None or c.get("rank1_here") is None
                     or abs(c["rank1_here"] - c["rank1_training_eval"]) < 1e-6 for c in check.values())
    roc = read_csv(exp_root / "matching" / "roc.csv")
    return pd.DataFrame(rows), unreliable, consistent, roc, res


def topk_table(exp_root: Path) -> pd.DataFrame:
    df = read_csv(exp_root / "topk" / "topk.csv")
    tar = [c for c in df.columns if c.startswith("TAR@")]
    cols = {"rank1": "Rank-1 (%)", "rank5": "Rank-5 (%)", "eer": "EER (%)",
            **{c: c.replace("TAR@", "TAR at FAR ") + " (%)" for c in tar}}
    df = to_percent(df, cols).rename(columns={"k": "K", "scope": "Scope", "probes": "Probe videos",
                                              "captures_per_eye": "Captures per eye used"})
    df["Captures per eye used"] = df["Captures per eye used"].round(2)
    return df.drop(columns=["reliable"], errors="ignore")


def quality_tables(exp_root: Path) -> dict:
    out = {}
    for path in sorted((exp_root / "quality").glob("by_*.csv")):
        df = read_csv(path)
        df = to_percent(df, {"rank1": "Rank-1 (%)"}).rename(columns={
            "captures": "Probe captures", "mean_genuine": "Mean score, right person",
            "mean_best_impostor": "Mean score, closest wrong person", "grade": "Grade",
            "iris_level": "Iris size level", "fallback": "Fallback capture", "dataset": "Dataset"})
        for col in ("Mean score, right person", "Mean score, closest wrong person"):
            if col in df:
                df[col] = df[col].round(3)
        out[path.stem.replace("by_", "").replace("_", " ")] = df
    return out


def motion_table(exp_root: Path) -> pd.DataFrame:
    df = read_csv(exp_root / "motion" / "motion.csv")
    if df.empty:
        return df
    df["blur_ratio"] = (100 * df["blur_ratio"]).round(0)
    df["blur_px_mean"] = df["blur_px_mean"].round(1)
    df["sharpness_median"] = df["sharpness_median"].round(1)
    tar = [c for c in df.columns if c.startswith("TAR@") and c != "TAR@line"]
    cols = {"grader_rejects_blurry": "Grader would skip as blurry (%)", "rank1": "Rank-1 (%)",
            "eer": "EER (%)", "TAR@line": "TAR at match line (%)", "FAR@line": "FAR at match line (%)",
            **{c: c.replace("TAR@", "TAR at FAR ") + " (%)" for c in tar}}
    return to_percent(df, cols).rename(columns={
        "blur_ratio": "Blur (% of crop width)", "scope": "Scope", "blur_px_mean": "Mean blur (px)",
        "sharpness_median": "Median sharpness"})


def speed_tables(exp_root: Path):
    res = load_json(exp_root / "speed" / "results.json")
    stages = read_csv(exp_root / "speed" / "stages.csv")
    for col in ("mean", "median", "p95"):
        stages[col] = stages[col].round(2)
    stages = to_percent(stages, {"share_of_total": "Share of total (%)"}).rename(columns={
        "stage": "Stage", "unit": "Unit", "mean": "Mean", "median": "Median", "p95": "95th percentile"})
    s = res["summary"]
    summary = pd.DataFrame([
        ("Videos timed", s["videos"]),
        ("Frames read per video (mean)", round(s["frames_per_video_mean"], 1)),
        ("Seconds of video read (mean)", round(s["seconds_read_mean"], 2)),
        ("Processing time per video, mean (s)", round(s["total_s_mean"], 2)),
        ("Processing time per video, median (s)", round(s["total_s_median"], 2)),
        ("Processing time per video, 95th percentile (s)", round(s["total_s_p95"], 2)),
        ("Videos stopped early (%)", pct(s["stopped_early"])),
    ], columns=["Item", "Value"])
    summary["Value"] = summary["Value"].astype(str)
    return res, stages, summary


def latest_tracking(tracking_root: Path) -> Path | None:
    return latest(tracking_root, "summary.json")


def tracking_tables(run_dir: Path):
    s = load_json(run_dir / "summary.json")
    tracks = read_csv(run_dir / "tracks.csv")
    table = pd.DataFrame([
        ("ChokePoint sequence", s["sequence"]),
        ("Seconds analyzed", f"{s['seconds_analyzed']:.0f}"),
        ("Frames analyzed", s["frames_analyzed"]),
        ("Person IDs given", s["people_tracked"]),
        ("YOLOX time per frame (median)", f"{s['detect_ms_per_frame_median']:.0f} ms"),
        ("Tracker time per frame (median)", f"{s['track_ms_per_frame_median']:.2f} ms"),
        ("Detector", f"YOLOX, {s['detector']['input_size']} px input"),
    ], columns=["Item", "Value"])
    table["Value"] = table["Value"].astype(str)
    return s, tracks, table