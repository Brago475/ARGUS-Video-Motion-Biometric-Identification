"""Experiment A: verification on unseen test people (TAR at FAR, EER, ROC and DET curves).

Example: python -m scripts.exp_matching
"""

import json

import pandas as pd

from experiments.data import (embeddings, experiments_config, load_encoder, load_split, model_dir,
                              print_table, save_results)
from experiments.protocol import assign_roles, far_key, roc_points, score, scopes, summarize


def main():
    cfg = experiments_config()
    df = load_split(cfg["split"])
    encoder = load_encoder()
    emb = embeddings(encoder, df, cfg["split"])
    roles = assign_roles(df)

    results, curves = {}, []
    for scope, mask in scopes(df):
        g, p = mask & (roles == "enroll"), mask & (roles == "probe")
        s = score(df[g], emb[g], df[p], emb[p])
        results[scope] = summarize(s, cfg["far_targets"], encoder.threshold, cfg["min_impostors_per_far"])
        genuine, impostor = s.split()
        curves += [{"scope": scope, **point} for point in roc_points(genuine, impostor, cfg["roc_points"])]

    reference = json.loads((model_dir() / "metrics.json").read_text()).get(cfg["split"], {})
    check = {scope: {"rank1_here": r.get("rank1"), "rank1_training_eval": reference.get(scope, {}).get("rank1")}
             for scope, r in results.items()}
    out = save_results("matching", {"split": cfg["split"], "threshold": encoder.threshold,
                                    "far_targets": cfg["far_targets"], "scopes": results,
                                    "check_against_training_eval": check},
                       {"roc": pd.DataFrame(curves)})

    rows, unreliable = [], []
    for scope, r in results.items():
        row = {"scope": scope, "subjects": r["subjects"], "probes": r["probes"],
               "rank1": r.get("rank1"), "eer": r.get("eer")}
        for far in cfg["far_targets"]:
            row[f"TAR@{far * 100:g}%"] = r.get(far_key(far))
            if not r.get(f"{far_key(far)}_reliable", True):
                unreliable.append(f"{scope} @ {far * 100:g}%")
        row["TAR@line"] = r.get("tar_at_threshold")
        row["FAR@line"] = r.get("far_at_threshold")
        row["rank1 Sunday"] = check[scope]["rank1_training_eval"]
        rows.append(row)
    print_table(pd.DataFrame(rows))
    if unreliable:
        print("Too few impostor scores to trust:", ", ".join(unreliable))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()