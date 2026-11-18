"""Experiment F: K sweep. Accuracy against the video time needed to collect K captures per eye.

Each K uses the captures and finish time of its own capture session
(scripts.build_ksweep_captures). Enrollment and probe videos use the same K, as in the app.

Example: python -m scripts.exp_ksweep
"""

import pandas as pd

from experiments.data import (embeddings, experiments_config, load_encoder, output_dir,
                              print_table, save_results, trained_datasets)
from experiments.protocol import assign_roles, far_key, score, scopes, summarize
from training.evaluate import VIDEO_KEY


def load(kind: str) -> pd.DataFrame:
    root = output_dir("ksweep") / "captures"
    frames = []
    for name in trained_datasets():
        path = root / name / f"{kind}.csv"
        if not path.exists():
            print(f"Skipping {name}: no {kind}.csv")
            continue
        df = pd.read_csv(path, dtype={"subject_id": str, "video_id": str})
        if kind == "manifest":
            df["image_path"] = [str(root / name / p) for p in df["path"]]
        frames.append(df)
    if not frames:
        raise SystemExit("No K sweep captures. Run: python -m scripts.build_ksweep_captures --dataset <name>")
    return pd.concat(frames, ignore_index=True)


def main():
    cfg = experiments_config()
    caps, videos = load("manifest"), load("videos")
    encoder = load_encoder()

    unique = caps.drop_duplicates("image_path").sort_values("image_path").reset_index(drop=True)
    unique_emb = embeddings(encoder, unique, "ksweep")
    position = pd.Series(range(len(unique)), index=unique["image_path"])
    emb = unique_emb[position[caps["image_path"]].to_numpy()]
    main_far = cfg["far_targets"][1] if len(cfg["far_targets"]) > 1 else cfg["far_targets"][0]

    rows = []
    for k in sorted(caps["k"].unique()):
        in_k = (caps["k"] == k).to_numpy()
        dk, ek = caps[in_k].reset_index(drop=True), emb[in_k]
        vk = videos[videos["k"] == k]
        roles = assign_roles(dk)
        for scope, mask in scopes(dk):
            g, p = mask & (roles == "enroll"), mask & (roles == "probe")
            s = score(dk[g], ek[g], dk[p], ek[p])
            r = summarize(s, cfg["far_targets"], encoder.threshold, cfg["min_impostors_per_far"])
            vs = vk if scope == "all" else vk[vk["dataset"] == scope]
            per_eye = dk[p].groupby(VIDEO_KEY + ["side"]).size()
            rows.append({
                "k": int(k), "scope": scope, "subjects": r["subjects"], "probes": r["probes"],
                "captures_per_eye": float(per_eye.mean()) if len(per_eye) else 0.0,
                "complete": float(vs["complete"].mean()) if len(vs) else None,
                "ready_median_s": float(vs["ready_s"].median()) if len(vs) else None,
                "ready_mean_s": float(vs["ready_s"].mean()) if len(vs) else None,
                "rank1": r.get("rank1"), "rank5": r.get("rank5"), "eer": r.get("eer"),
                f"TAR@{main_far * 100:g}%": r.get(far_key(main_far)),
                "reliable": r.get(f"{far_key(main_far)}_reliable"),
            })

    table = pd.DataFrame(rows)
    out = save_results("ksweep", {"split": cfg["split"], "k_values": cfg["ksweep"]["k_values"],
                                  "rows": rows}, {"ksweep": table})
    print_table(table)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()