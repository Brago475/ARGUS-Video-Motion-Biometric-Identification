"""Loads the capture dataset and builds training inputs."""

import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from models.preprocess import MEAN, STD, enhance_resize

cv2.setNumThreads(0)  # data loader workers already run in parallel

INPUT_COLUMNS = {"eye": "path", "iris_masked": "masked_path", "iris_map": "map_path"}


def locate_data(root: Path, work_dir: Path) -> Path:
    """Return the folder holding splits.json, extracting zip uploads into work_dir if needed."""
    found = sorted(root.rglob("splits.json"))
    if not found:
        for archive in sorted(root.rglob("*.zip")):
            with zipfile.ZipFile(archive) as z:
                z.extractall(work_dir / archive.stem)
        found = sorted(work_dir.rglob("splits.json"))
    if not found:
        raise FileNotFoundError(f"No splits.json under {root}")
    return found[0].parent


def load_captures(data_dir: Path, datasets: list[str], input_kind: str = "eye",
                  min_coverage: float | None = None) -> pd.DataFrame:
    """One row per capture with its split, model input path, and per-eye class key.

    input_kind picks the image: "eye" (eye crop), "iris_masked", or "iris_map" (from
    build_iris_inputs). When min_coverage is set, only captures with iris inputs whose
    iris map coverage reaches it are kept; iris inputs always need it.
    """
    if input_kind != "eye" and min_coverage is None:
        raise ValueError("Iris inputs need min_coverage")
    with open(data_dir / "splits.json") as f:
        splits = json.load(f)["datasets"]

    frames = []
    for name in datasets:
        manifest = data_dir / name / "manifest.csv"
        if not manifest.exists():
            print(f"Skipping {name}: no manifest.csv")
            continue
        df = pd.read_csv(manifest, dtype={"subject_id": str, "video_id": str})
        if min_coverage is not None:
            iris_csv = data_dir / name / "iris_inputs.csv"
            if not iris_csv.exists():
                print(f"Skipping {name}: no iris_inputs.csv")
                continue
            df = df.merge(pd.read_csv(iris_csv), on="path", how="inner")
            before = len(df)
            df = df[df["map_coverage"] >= min_coverage]
            print(f"{name}: kept {len(df)} of {before} captures with iris map coverage >= {min_coverage}")
        df["image_path"] = [str(data_dir / name / p) for p in df[INPUT_COLUMNS[input_kind]]]
        df["split"] = df["subject_id"].map(splits.get(name, {}))
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No usable manifests found in {data_dir}")

    df = pd.concat(frames, ignore_index=True)
    missing = int(df["split"].isna().sum())
    if missing:
        raise ValueError(f"{missing} captures belong to subjects missing from splits.json")
    df["class_key"] = df["subject_id"] + "_" + df["side"]
    return df


class TrainTransform:
    """Augmentation for moving, low-quality video. No horizontal flip, since it swaps eye sides.

    Iris maps are shifted along the angle instead of rotated, which matches turning the eye.
    """

    def __init__(self, cfg: dict):
        model, aug = cfg["model"], cfg["augment"]
        self.size, self.enhance, self.mild = model["input_size"], model["enhance"], model["mild"]
        self.aug = aug
        self.is_map = cfg["data"]["input"] == "iris_map"
        geometry = [] if self.is_map else [
            transforms.RandomResizedCrop(self.size, scale=tuple(aug["crop_scale"]), ratio=(0.9, 1.1)),
            transforms.RandomRotation(aug["rotation_deg"]),
        ]
        self.ops = transforms.Compose(geometry + [
            transforms.ColorJitter(*aug["color_jitter"]),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=tuple(aug["blur_sigma"]))],
                                   p=aug["blur_p"]),
            transforms.ToTensor(),
            transforms.Normalize(MEAN.tolist(), STD.tolist()),
        ])

    def __call__(self, crop_bgr):
        if self.is_map:
            limit = int(crop_bgr.shape[1] * self.aug["rotation_deg"] / 360)
            crop_bgr = np.roll(crop_bgr, random.randint(-limit, limit), axis=1)
        elif random.random() < self.aug["low_res_p"]:
            h, w = crop_bgr.shape[:2]
            side = random.randint(*self.aug["low_res_size"])
            if side < w:
                small = cv2.resize(crop_bgr, (side, side), interpolation=cv2.INTER_AREA)
                crop_bgr = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        image = enhance_resize(crop_bgr, self.size, self.enhance, self.mild)
        return self.ops(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))


class CropDataset(Dataset):
    def __init__(self, paths: list[str], labels: list[int], transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        crop = cv2.imread(self.paths[i])
        if crop is None:
            raise FileNotFoundError(self.paths[i])
        return self.transform(crop), self.labels[i]