"""Builds iris-only training inputs from a capture dataset with the ARGUS At-UNet.

For each capture, writes two images inside the capture dataset:
  iris_masked/<path>  the eye crop with everything outside the iris set to gray
  iris_map/<path>     the iris ring unwrapped into a strip, gray where hidden
and iris_inputs.csv with the mask share and map coverage of each capture.
Captures already in iris_inputs.csv are skipped, so a stopped run can be resumed.

Example: python -m scripts.build_iris_inputs --dataset ravdess
"""

import argparse

import cv2
import pandas as pd
from tqdm import tqdm

from models.segmenter import IrisSegmenter
from pipeline.config import captures_dir, load_config
from pipeline.iris_inputs import map_image, masked_iris

FIELDS = ["path", "masked_path", "map_path", "mask_share", "map_coverage"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    seg_cfg = load_config("segmentation")
    fill = seg_cfg["inputs"]["fill"]
    root = captures_dir(data_cfg) / args.dataset
    caps = pd.read_csv(root / "manifest.csv")
    out_csv = root / "iris_inputs.csv"
    done = set(pd.read_csv(out_csv)["path"]) if out_csv.exists() else set()
    todo = caps[~caps["path"].isin(done)].reset_index(drop=True)
    print(f"{args.dataset}: {len(caps)} captures, {len(done)} already done, {len(todo)} to do")

    segmenter = IrisSegmenter.from_config()
    batch = seg_cfg["batch_size"]
    for start in tqdm(range(0, len(todo), batch), desc=args.dataset, unit="batch"):
        chunk = todo.iloc[start:start + batch]
        crops = [cv2.imread(str(root / p)) for p in chunk["path"]]
        masks = segmenter.masks(crops)
        rows = []
        for cap, crop, mask in zip(chunk.itertuples(), crops, masks):
            masked_path, map_path = f"iris_masked/{cap.path}", f"iris_map/{cap.path}"
            strip, coverage = map_image(crop, mask, float(cap.iris_diameter_px), seg_cfg["mapping"], fill)
            for rel, image in ((masked_path, masked_iris(crop, mask, fill)), (map_path, strip)):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(root / rel), image)
            rows.append({"path": cap.path, "masked_path": masked_path, "map_path": map_path,
                         "mask_share": round(float(mask.mean()), 4), "map_coverage": round(coverage, 4)})
        pd.DataFrame(rows, columns=FIELDS).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)

    result = pd.read_csv(out_csv)
    print(f"\n{args.dataset}: {len(result)} captures with iris inputs")
    print(f"  no iris found: {(result['mask_share'] == 0).mean():.1%}")
    print(f"  iris map coverage: median {result['map_coverage'].median():.2f}, "
          f"10th percentile {result['map_coverage'].quantile(0.1):.2f}")
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    main()