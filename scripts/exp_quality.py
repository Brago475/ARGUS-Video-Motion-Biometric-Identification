"""Experiment C: accuracy per quality level. Each probe capture is matched alone against same-eye templates.

Example: python -m scripts.exp_quality
"""

import numpy as np
import pandas as pd

from experiments.data import embeddings, experiments_config, load_encoder, load_split, print_table, save_results
from experiments.protocol import assign_roles
from pipeline.config import load_config
from pipeline.render import iris_level
from training.evaluate import SIDES, video_templates

FACTORS = {"grade": "grade", "iris_level": "iris_diameter_px", "fallback": "fallback"}


def main():
    cfg = experiments_config()
    levels = load_config("segmentation")["iris_levels"]
    df = load_split(cfg["split"])
    encoder = load_encoder()
    emb = embeddings(encoder, df, cfg["split"])
    roles = assign_roles(df)

    g = roles == "enroll"
    g_videos, g_mats, g_masks = video_templates(df[g], emb[g])
    col = {sid: j for j, sid in enumerate(g_videos["subject_id"])}
    probes = df[(roles == "probe") & df["subject_id"].isin(col).to_numpy()]

    parts = []
    for side in SIDES:
        rows = probes[probes["side"] == side]
        if rows.empty:
            continue
        sims = emb[rows.index.to_numpy()] @ g_mats[side].T
        sims[:, ~g_masks[side]] = -np.inf
        true = rows["subject_id"].map(col).to_numpy()
        genuine = sims[np.arange(len(rows)), true]
        impostor = sims.copy()
        impostor[np.arange(len(rows)), true] = -np.inf
        best_impostor = impostor.max(axis=1)
        parts.append(rows.assign(genuine=genuine, best_impostor=best_impostor,
                                 hit=np.isfinite(genuine) & (genuine >= best_impostor)))
    rec = pd.concat(parts)

    missing = [c for c in FACTORS.values() if c not in rec.columns]
    if missing:
        print("Manifest has no column(s):", ", ".join(missing))
    if "iris_diameter_px" in rec.columns:
        rec["iris_level"] = rec["iris_diameter_px"].map(lambda d: iris_level(d, levels)[0])

    def group(keys):
        return (rec.groupby(keys)
                .agg(captures=("hit", "size"), rank1=("hit", "mean"),
                     mean_genuine=("genuine", "mean"), mean_best_impostor=("best_impostor", "mean"))
                .reset_index())

    tables = {}
    for factor, column in FACTORS.items():
        if column in rec.columns:
            tables[f"by_{factor}"] = group([factor])
    tables["by_dataset"] = group(["dataset"])
    if "iris_level" in rec.columns:
        tables["by_dataset_and_iris_level"] = group(["dataset", "iris_level"])

    out = save_results("quality", {"split": cfg["split"], "probe_captures": len(rec),
                                   "iris_levels": levels,
                                   "tables": {k: v.to_dict(orient="records") for k, v in tables.items()}},
                       tables)
    for name, table in tables.items():
        print(f"\n{name}")
        print_table(table)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()