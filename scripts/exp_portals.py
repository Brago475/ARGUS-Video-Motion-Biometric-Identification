"""Experiment G: portal 1 vs portal 2. The same people found at another entrance a month later.

Runs scripts.match_locations on every pair in configs/experiments.yaml. Calibration pairs
run first with the current model and set the match line; they are never tested. Same-day
pairs at one portal are the baseline for the cross-portal pairs.

Example: python -m scripts.exp_portals
"""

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


def run_pair(pair: list[str], calibrate: list[str] | None = None, far: float | None = None) -> dict:
    cmd = [sys.executable, "-m", "scripts.match_locations", "--location1", pair[0], "--location2", pair[1]]
    if calibrate:
        cmd += ["--calibrate", *calibrate, "--far", str(far)]
    subprocess.run(cmd, check=True)
    return json.loads((resolve_path("outputs/matching") / pair_name(pair) / "summary.json").read_text())


def main():
    cfg = experiments_config()["portals"]
    calibration = [pair_name(p) for p in cfg["calibrate"]]

    for pair in cfg["calibrate"]:
        run_pair(pair)

    rows = []
    for kind, pairs in cfg["tests"].items():
        for pair in pairs:
            if pair_name(pair) in calibration:
                raise SystemExit(f"{pair_name(pair)} is a calibration pair and cannot be tested.")
            summary = run_pair(pair, calibration, cfg["far"])
            rows.append({"kind": kind, "location1": pair[0], "location2": pair[1],
                         **{c: summary.get(c) for c in COLUMNS}})

    table = pd.DataFrame(rows)
    totals = table.groupby("kind")[["evaluated_pairs", "accepted", "accepted_correct", "accepted_wrong"]].sum()
    totals["rank1_pooled"] = [
        float((table[table["kind"] == k]["rank1"] * table[table["kind"] == k]["evaluated_pairs"]).sum()
              / max(totals.loc[k, "evaluated_pairs"], 1)) for k in totals.index]
    out = save_results("portals", {"far": cfg["far"], "calibration_pairs": calibration, "rows": rows,
                                   "totals": totals.reset_index().to_dict("records")},
                       {"portals": table, "totals": totals.reset_index()})
    print_table(table)
    print()
    print_table(totals.reset_index())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()