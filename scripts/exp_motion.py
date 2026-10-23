"""Experiment D: motion levels. Probe captures get linear motion blur of growing length; enrollment stays clean.

Example: python -m scripts.exp_motion
"""

import cv2
import numpy as np
import pandas as pd

from experiments.blur import motion_blur
from experiments.data import (dataset_pipeline_cfg, embeddings, experiments_config, load_encoder, load_split,
                              print_table, save_results)
from experiments.protocol import assign_roles, far_key, score, scopes, summarize
from pipeline.quality import sharpness


def main():
    cfg = experiments_config()
    mcfg = cfg["motion"]
    df = load_split(cfg["split"])
    encoder = load_encoder()
    emb = embeddings(encoder, df, cfg["split"])
    roles = assign_roles(df)
    g = roles == "enroll"
    probe_idx = np.flatnonzero(roles == "probe")
    probe_df = df.iloc[probe_idx].reset_index(drop=True)

    rng = np.random.default_rng(mcfg["seed"])
    angles = rng.uniform(0, 180, len(probe_idx))
    crops = [cv2.imread(path) for path in probe_df["image_path"]]
    quality = {name: dataset_pipeline_cfg(name)["quality"] for name in probe_df["dataset"].unique()}
    size = next(iter(quality.values()))["sharpness_size_px"]
    medium = probe_df["dataset"].map({n: q["sharpness"]["medium"] for n, q in quality.items()}).to_numpy()
    main_far = cfg["far_targets"][1] if len(cfg["far_targets"]) > 1 else cfg["far_targets"][0]

    rows = []
    for ratio in mcfg["blur_ratios"]:
        lengths = np.array([ratio * c.shape[1] for c in crops])
        if ratio == 0:
            blurred, p_emb = crops, emb[probe_idx]
        else:
            blurred = [motion_blur(c, n, a) for c, n, a in zip(crops, lengths, angles)]
            p_emb = encoder.embed(blurred)
        sharp = np.array([sharpness(b, size) for b in blurred])
        rejected = sharp < medium
        for scope, mask in scopes(df):
            pm = mask[probe_idx]
            s = score(df[g & mask], emb[g & mask], probe_df[pm], p_emb[pm])
            r = summarize(s, cfg["far_targets"], encoder.threshold, cfg["min_impostors_per_far"])
            rows.append({"blur_ratio": ratio, "scope": scope,
                         "blur_px_mean": float(lengths[pm].mean()),
                         "sharpness_median": float(np.median(sharp[pm])),
                         "grader_rejects_blurry": float(rejected[pm].mean()),
                         "rank1": r.get("rank1"), "eer": r.get("eer"),
                         f"TAR@{main_far * 100:g}%": r.get(far_key(main_far)),
                         "TAR@line": r.get("tar_at_threshold"), "FAR@line": r.get("far_at_threshold")})
        print(f"blur ratio {ratio}: done")

    table = pd.DataFrame(rows)
    out = save_results("motion", {"split": cfg["split"], "blur_ratios": mcfg["blur_ratios"],
                                  "seed": mcfg["seed"], "rows": rows}, {"motion": table})
    print_table(table)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()