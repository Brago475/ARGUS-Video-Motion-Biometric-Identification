"""Reads result files into tables for the report. The one place for pct, read_csv, and load_json."""

import json
from pathlib import Path

import pandas as pd
import yaml

SPLITS = ("train", "val", "test")


def pct(value):
    """Fraction as a percent rounded to 2 places; None for missing values."""
    return None if value is None or pd.isna(value) else round(100 * float(value), 2)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"subject_id": str, "video_id": str})


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load_splits(captures_root: Path) -> dict:
    with open(captures_root / "splits.json") as f:
        return json.load(f)["datasets"]


def is_true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().eq("true")


def dataset_overview(captures_root: Path, splits: dict) -> pd.DataFrame:
    rows = []
    for name, assignment in splits.items():
        videos = read_csv(captures_root / name / "videos.csv")
        caps = read_csv(captures_root / name / "manifest.csv")
        counts = pd.Series(assignment).value_counts()
        rows.append({
            "Dataset": name,
            "People": len(assignment),
            **{s.capitalize(): int(counts.get(s, 0)) for s in SPLITS},
            "Videos": len(videos),
            "Captures": len(caps),
            "People with captures": int(caps["subject_id"].nunique()) if len(caps) else 0,
        })
    return pd.DataFrame(rows)


def capture_stats(captures_root: Path, names) -> pd.DataFrame:
    rows = []
    for name in names:
        videos = read_csv(captures_root / name / "videos.csv")
        caps = read_csv(captures_root / name / "manifest.csv")
        if videos.empty:
            continue
        grades = caps["grade"].value_counts()
        rows.append({
            "Dataset": name,
            "Captures": len(caps),
            "High": int(grades.get("high", 0)),
            "Medium": int(grades.get("medium", 0)),
            "Fallback (labeled)": int(is_true(caps["fallback"]).sum()) if "fallback" in caps else 0,
            "Videos with no capture": int(((videos["right"] == 0) & (videos["left"] == 0)).sum()),
            "Stopped early (%)": round(100 * is_true(videos["stopped_early"]).mean(), 1),
            "Median iris (px)": round(float(caps["iris_diameter_px"].median()), 1),
            "Median time per video (s)": round(float(videos["seconds"].median()), 2),
        })
    return pd.DataFrame(rows)


def profile_table(profiles_dir: Path, names) -> pd.DataFrame:
    rows = []
    for name in names:
        path = profiles_dir / f"{name}.yaml"
        if not path.exists():
            continue
        with open(path) as f:
            p = yaml.safe_load(f)
        q, cal = p["quality"], p.get("calibrated", {})
        rows.append({
            "Dataset": name,
            "Iris medium (px)": q["iris_diameter_px"]["medium"],
            "Iris high (px)": q["iris_diameter_px"]["high"],
            "Sharpness medium": q["sharpness"]["medium"],
            "Sharpness high": q["sharpness"]["high"],
            "Calibrated on (people)": cal.get("subjects_seen", cal.get("subjects")),
            "Eye observations": cal.get("eye_observations"),
        })
    return pd.DataFrame(rows)


def load_runs(models_root: Path, runs: dict) -> dict:
    out = {}
    for label, folder in runs.items():
        path = models_root / folder / "metrics.json"
        if path.exists():
            with open(path) as f:
                out[label] = json.load(f)
    return out


def results_table(runs: dict) -> pd.DataFrame:
    rows = []
    for label, m in runs.items():
        test, val = m["test"]["all"], m["val"]["all"]
        rows.append({
            "Run": label,
            "Best epoch": m["best_epoch"],
            "Test Rank-1 (%)": pct(test.get("rank1")),
            "Test Rank-5 (%)": pct(test.get("rank5")),
            "Test EER (%)": pct(test.get("eer")),
            "Cross-session Rank-1 (%)": pct(m["test"].get("vidtimit", {}).get("rank1_cross_session")),
            "Val Rank-1 (%)": pct(val.get("rank1")),
            "Val EER (%)": pct(val.get("eer")),
            "Test probes": test.get("probes"),
        })
    return pd.DataFrame(rows)


def per_dataset_table(runs: dict) -> pd.DataFrame:
    rows = []
    for label, m in runs.items():
        for scope, s in m["test"].items():
            if scope == "all":
                continue
            rows.append({"Run": label, "Dataset": scope, "People": s.get("subjects"),
                         "Probes": s.get("probes"), "Rank-1 (%)": pct(s.get("rank1")),
                         "EER (%)": pct(s.get("eer"))})
    return pd.DataFrame(rows)


def chosen_run(runs: dict) -> str | None:
    """Trained run with the best validation Rank-1, lower validation EER breaking ties."""
    trained = {k: v for k, v in runs.items() if v["best_epoch"] > 0}
    if not trained:
        return None

    def key(item):
        val = item[1]["val"]["all"]
        eer = val.get("eer")
        return (val.get("rank1") or 0.0, -(eer if eer is not None else 1.0))

    return max(trained.items(), key=key)[0]


def live_table(reports_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(reports_dir.glob("live_eval_*.json")):
        with open(path) as f:
            s = json.load(f)["summary"]
        rows.append({
            "Dataset": s["dataset"], "Split": s["split"], "Model": s["model"],
            "Enrolled": s["enrolled"], "Probe videos": s["probes"],
            "Rank-1 (%)": pct(s["rank1"]), "Cross-session Rank-1 (%)": pct(s["cross_session_rank1"]),
            "Correct and above threshold (%)": pct(s["accepted_correct"]),
            "Median s per video": round(s["median_total_s"], 2),
            "Detect ms per frame": round(s["median_detect_ms_per_frame"], 1),
            "Embed ms": round(s["median_embed_ms"]),
            "Stopped early (%)": pct(s["stopped_early"]),
        })
    return pd.DataFrame(rows)