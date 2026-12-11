"""Deeper success score for the paper, built from saved results; nothing is re-run.

Reads the cached test embeddings and the saved experiment, ChokePoint capture and tracking
results, and writes outputs/experiments/success/: results.json, summary.csv (headline metrics
with 95% confidence intervals per scope), cmc.csv, coverage.csv, funnel.csv, portals.csv and
breakdowns.csv. Each run also adds one row to history.csv for the Reports page.

Example: python -m scripts.success_score
         python -m scripts.success_score --draws 200
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.data import embeddings, experiments_config, load_encoder, load_split, output_dir, print_table, save_results
from experiments.protocol import assign_roles
from experiments.success import (COVERAGE_PX, bootstrap, chokepoint_funnel, cmc, coverage, far_name, metrics,
                                 read_json, subject_scores)
from pipeline import __version__
from pipeline.config import load_config, resolve_path

FAR_FLOOR = 0.001
KSWEEP_K = (1, 2, 3, 5, 10)
HISTORY_FIELDS = ["scored_at", "version", "split", "draws", "rank1", "rank1_low", "rank1_high",
                  "eer", "tar", "tar_low", "tar_high", "tar_far"]


def clean(value):
    """JSON-safe copy: numpy values become plain numbers, NaN and infinity become null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def first_value(row: dict) -> str:
    return str(next(iter(row.values()), ""))


def breakdown_rows() -> list[dict]:
    rows = []
    ksweep = read_json(output_dir("ksweep") / "results.json") or {}
    for r in ksweep.get("rows", []):
        if r.get("scope") == "all" and r.get("k") in KSWEEP_K:
            rows.append({"table": "images per eye", "group": f"K={r['k']}",
                         **{k: r.get(k) for k in ("probes", "rank1", "eer", "TAR@0.1%", "ready_median_s")}})
    quality = (read_json(output_dir("quality") / "results.json") or {}).get("tables", {})
    for name, label in (("by_iris_level", "iris size level"), ("by_dataset", "dataset quality")):
        for r in quality.get(name, []):
            rows.append({"table": label, "group": first_value(r), **r})
    motion = read_json(output_dir("motion") / "results.json") or {}
    for r in motion.get("rows", []):
        if r.get("scope") == "all":
            rows.append({"table": "motion blur", "group": f"blur ratio {r.get('blur_ratio')}",
                         **{k: r.get(k) for k in ("rank1", "eer", "TAR@0.1%", "sharpness_median")}})
    portals = read_json(output_dir("portals") / "results.json") or {}
    for r in portals.get("totals", []):
        rows.append({"table": "ChokePoint portals", "group": r.get("kind"), **r})
    return rows


def append_history(folder: Path, row: dict) -> None:
    """One row per run, so the Reports page can show the score over time."""
    path = folder / "history.csv"
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k) for k in HISTORY_FIELDS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=1000, help="bootstrap draws for the confidence intervals")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = experiments_config()
    fars = [f for f in cfg["far_targets"] if f >= FAR_FLOOR]
    df = load_split(cfg["split"])
    encoder = load_encoder()
    emb = embeddings(encoder, df, cfg["split"])
    roles = np.asarray(assign_roles(df))
    line = float(encoder.threshold)
    keys = ["rank1", "rank5", "eer", *[far_name(f) for f in fars], "tar_at_line", "far_at_line"]

    summary, cmc_rows, cov_rows = [], [], []
    scopes = [("all", np.ones(len(df), dtype=bool))]
    scopes += [(name, (df["dataset"] == name).to_numpy()) for name in sorted(df["dataset"].unique())]
    for scope, mask in scopes:
        probes, t = subject_scores(df[mask].reset_index(drop=True), emb[mask], roles[mask])
        idx = np.arange(len(probes))
        point = metrics(t, idx, fars, line)
        ci = bootstrap(t, probes["subject_id"].to_numpy(), fars, line, args.draws, args.seed)
        row = {"scope": scope, "subjects": int(probes["subject_id"].nunique()), "probes": point["probes"],
               "probes_without_shared_eye": int((~t["usable"]).sum())}
        for key in keys:
            low, high = ci.get(key, (None, None))
            row.update({key: point.get(key), f"{key}_low": low, f"{key}_high": high})
        summary.append(row)
        cmc_rows += [{"scope": scope, **r} for r in cmc(t, idx)]
        cov_rows += [{"scope": scope, **r} for r in coverage(t, probes["iris_px"].to_numpy(), idx, line)]
        print(f"{scope}: {row['probes']} probes scored")

    track_cfg = load_config("tracking")
    funnel = chokepoint_funnel(resolve_path(track_cfg["capture"]["output_dir"]), resolve_path(track_cfg["output_dir"]))
    portals = read_json(output_dir("portals") / "results.json") or {}
    breakdowns = breakdown_rows()
    speed = read_json(output_dir("speed") / "results.json") or {}
    scored_at = datetime.now().isoformat(timespec="seconds")

    tables = {"summary": pd.DataFrame(summary), "cmc": pd.DataFrame(cmc_rows), "coverage": pd.DataFrame(cov_rows),
              "funnel": funnel, "portals": pd.DataFrame(portals.get("rows", [])),
              "breakdowns": pd.DataFrame(breakdowns)}
    data = clean({"scored_at": scored_at, "version": __version__, "split": cfg["split"], "match_line": line,
                  "far_targets": fars, "bootstrap": {"draws": args.draws, "seed": args.seed, "unit": "subject"},
                  "coverage_iris_px": list(COVERAGE_PX), "summary": summary, "cmc": cmc_rows,
                  "coverage": cov_rows, "funnel": funnel.to_dict("records"),
                  "portals": portals.get("rows", []), "portal_totals": portals.get("totals", []),
                  "breakdowns": breakdowns,
                  "speed": {k: speed.get(k) for k in ("device", "summary", "stages")}})
    out = Path(save_results("success", data, tables))

    tar = far_name(fars[-1])
    overall = summary[0]
    append_history(out if out.is_dir() else out.parent, clean({
        "scored_at": scored_at, "version": __version__, "split": cfg["split"], "draws": args.draws,
        "rank1": overall.get("rank1"), "rank1_low": overall.get("rank1_low"), "rank1_high": overall.get("rank1_high"),
        "eer": overall.get("eer"), "tar": overall.get(tar), "tar_low": overall.get(f"{tar}_low"),
        "tar_high": overall.get(f"{tar}_high"), "tar_far": fars[-1]}))

    headline = ["scope", "subjects", "probes", "rank1", "rank1_low", "rank1_high", "eer",
                tar, f"{tar}_low", f"{tar}_high"]
    print_table(tables["summary"][headline])
    print()
    print_table(tables["coverage"][tables["coverage"]["scope"] == "all"])
    if not funnel.empty:
        print()
        print_table(funnel[[c for c in funnel.columns if not c.startswith("rejected:")]])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()