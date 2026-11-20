"""Deblurs every kept ChokePoint eye capture with NAFNet into a parallel captures folder.

The capture lists are copied unchanged, so tracking, capture choices, and ground truth stay
identical and only the pixels of the kept crops differ. Matching on this folder is the
enhancement-on condition; the original folder is enhancement-off.

Output: <deblurred_dir>/<sequence>/ with the same CSV files plus deblur.csv (sharpness
before and after, time per crop). Finished sequences are skipped on rerun.

Example: python -m scripts.deblur_captures
         python -m scripts.deblur_captures --sequence P1E_S1_C1
"""

import argparse
import shutil
import time

import cv2
import pandas as pd
from tqdm import tqdm

from experiments.data import experiments_config
from models.nafnet import Deblurrer
from pipeline.config import load_config, resolve_path


def sharpness(bgr) -> float:
    """Laplacian variance at the crop's own size."""
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", nargs="*", help="default: every captured sequence")
    args = parser.parse_args()

    cfg = experiments_config()["enhancement"]
    live = load_config("live")
    src_root = resolve_path(load_config("tracking")["capture"]["output_dir"])
    dst_root = resolve_path(cfg["deblurred_dir"])
    deblur = Deblurrer(resolve_path(cfg["nafnet_weights"]), live["device"], live["threads"])

    sequences = args.sequence or sorted(p.name for p in src_root.iterdir() if p.is_dir())
    for seq in sequences:
        src, dst = src_root / seq, dst_root / seq
        if (dst / "deblur.csv").exists():
            print(f"{seq}: already done")
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.csv"):
            shutil.copy2(f, dst / f.name)

        rows = []
        for rel in tqdm(pd.read_csv(src / "manifest.csv")["path"], desc=seq, unit="crop"):
            img = cv2.imread(str(src / rel))
            start = time.perf_counter()
            out = deblur(img)
            ms = (time.perf_counter() - start) * 1000
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst / rel), out)
            rows.append({"path": rel, "width": img.shape[1], "height": img.shape[0],
                         "sharpness_before": round(sharpness(img), 2),
                         "sharpness_after": round(sharpness(out), 2), "ms": round(ms, 1)})

        # Written last so a stopped run never marks a sequence done
        table = pd.DataFrame(rows)
        table.to_csv(dst / "deblur.csv", index=False)
        if len(table):
            print(f"{seq}: {len(table)} crops, sharpness median {table['sharpness_before'].median():.1f} "
                  f"to {table['sharpness_after'].median():.1f}, {table['ms'].median():.0f} ms per crop")
    print(f"Saved {dst_root}")


if __name__ == "__main__":
    main()