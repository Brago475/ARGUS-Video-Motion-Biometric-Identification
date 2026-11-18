"""Experiment G: portal 1 vs portal 2. The same people found at another entrance a month later.

Runs scripts.match_locations on every pair in configs/experiments.yaml. Calibration pairs
run first with the current model and set the match line; they are never tested. Same-day
pairs at one portal are the baseline for the cross-portal pairs.

--variant nafnet runs the same pairs on the NAFNet-deblurred captures
(scripts.deblur_captures), with its own calibration, for enhancement on vs off.

Example: python -m scripts.exp_portals
         python -m scripts.exp_portals --variant nafnet
"""

import argparse
import json
import subprocess
import sys

import pandas as pd

from experiments.data import experiments_config, print_table, save_results
from pipeline.config import resolve_path

COLUMNS = ["people_location1", "people_location2", "evaluated_pairs", "rank1", "rank5",
           "rank1_adjusted", "median_true_rank", "threshold", "accepted", "accepted_correct",
           "accepted_wrong", "precision", "true_accept_rate", "missed_same_person"]


def pair_name(pair: list[str]) -> str:
    return f"{pair[0]}__{pair[1]}"


def run_pair(pair: list[str], extra: list[str], matching_dir: str,
             calibrate: list[str] | None = None, far: float | None = None) -> dict:
    cmd = [sys.executable, "-m", "scripts.match_locations", "--location1", pair[0],
           "--location2", pair[1], "--matching-dir", matching_dir, *extra]
    if calibrate:
        cmd += ["--calibrate", *calibrate, "--far", str(far)]
    subprocess.run(cmd, check=True)
    return json.loads((resolve_path(matching_dir) / pair_name(pair) / "summary.json").read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["original", "nafnet"], default="original")
    args = parser.parse_args()

    exp_cfg = experiments_config()
    cfg = exp_cfg["portals"]
    if args.variant == "nafnet":
        enh = exp_cfg["enhancement"]
        extra, matching_dir, name = ["--captures-dir", enh["deblurred_dir"]], enh["matching_dir"], "portals_nafnet"
    else:
        extra, matching_dir, name = [], "outputs/matching", "portals"
    calibration = [pair_name(p) for p in cfg["calibrate"]]

    for pair in cfg["calibrate"]:
        run_pair(pair, extra, matching_dir)

    rows = []
    for kind, pairs in cfg["tests"].items():
        for pair in pairs:
            if pair_name(pair) in calibration:
                raise SystemExit(f"{pair_name(pair)} is a calibration pair and cannot be tested.")
            summary = run_pair(pair, extra, matching_dir, calibration, cfg["far"])
            rows.append({"kind": kind, "location1": pair[0], "location2": pair[1],
                         **{c: summary.get(c) for c in COLUMNS}})

    table = pd.DataFrame(rows)
    totals = table.groupby("kind")[["evaluated_pairs", "accepted", "accepted_correct", "accepted_wrong"]].sum()
    totals["rank1_pooled"] = [
        float((table[table["kind"] == k]["rank1"] * table[table["kind"] == k]["evaluated_pairs"]).sum()
              / max(totals.loc[k, "evaluated_pairs"], 1)) for k in totals.index]
    out = save_results(name, {"variant": args.variant, "far": cfg["far"], "calibration_pairs": calibration,
                              "rows": rows, "totals": totals.reset_index().to_dict("records")},
                       {"portals": table, "totals": totals.reset_index()})
    print_table(table)
    print()
    print_table(totals.reset_index())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()