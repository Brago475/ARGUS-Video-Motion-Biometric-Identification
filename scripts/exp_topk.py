"""Experiment B: single picture vs. Top-K fusion. Probes use only their K best captures per eye.

Example: python -m scripts.exp_topk
"""

import pandas as pd

from experiments.data import embeddings, experiments_config, load_encoder, load_split, print_table, save_results
from experiments.protocol import assign_roles, far_key, score, scopes, summarize
from training.evaluate import VIDEO_KEY


def main():
    cfg = experiments_config()
    df = load_split(cfg["split"])
    encoder = load_encoder()
    emb = embeddings(encoder, df, cfg["split"])
    roles = assign_roles(df)
    order = df["order"].to_numpy()
    main_far = cfg["far_targets"][1] if len(cfg["far_targets"]) > 1 else cfg["far_targets"][0]

    rows = []
    for k in cfg["topk"]:
        for scope, mask in scopes(df):
            g = mask & (roles == "enroll")
            p = mask & (roles == "probe") & (order <= k)
            s = score(df[g], emb[g], df[p], emb[p])
            r = summarize(s, cfg["far_targets"], encoder.threshold, cfg["min_impostors_per_far"])
            per_eye = df[p].groupby(VIDEO_KEY + ["side"]).size()
            rows.append({"k": k, "scope": scope, "probes": r["probes"],
                         "captures_per_eye": float(per_eye.mean()) if len(per_eye) else 0.0,
                         "rank1": r.get("rank1"), "rank5": r.get("rank5"), "eer": r.get("eer"),
                         f"TAR@{main_far * 100:g}%": r.get(far_key(main_far)),
                         "reliable": r.get(f"{far_key(main_far)}_reliable")})
    table = pd.DataFrame(rows)
    out = save_results("topk", {"split": cfg["split"], "topk": cfg["topk"], "rows": rows}, {"topk": table})
    print_table(table)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()