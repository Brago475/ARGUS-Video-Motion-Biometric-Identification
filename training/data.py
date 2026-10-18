"""Loads the capture dataset and builds training inputs."""

import json
import random
import zipfile
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from models.preprocess import MEAN, STD, enhance_resize

cv2.setNumThreads(0)  # data loader workers already run in parallel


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


def load_captures(data_dir: Path, datasets: list[str]) -> pd.DataFrame:
    """One row per capture with its split, image path, and per-eye class key."""
    with open(data_dir / "splits.json") as f:
        splits = json.load(f)["datasets"]

    frames = []
    for name in datasets:
        manifest = data_dir / name / "manifest.csv"
        if not manifest.exists():
            print(f"Skipping {name}: no manifest.csv")
            continue
        df = pd.read_csv(manifest, dtype={"subject_id": str, "video_id": str})
        df["split"] = df["subject_id"].map(splits.get(name, {}))
        df["image_path"] = [str(data_dir / name / p) for p in df["path"]]
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No manifests found in {data_dir}")

    df = pd.concat(frames, ignore_index=True)
    missing = int(df["split"].isna().sum())
    if missing:
        raise ValueError(f"{missing} captures belong to subjects missing from splits.json")
    df["class_key"] = df["subject_id"] + "_" + df["side"]
    return df


class TrainTransform:
    """Augmentation for moving, low-quality video. No horizontal flip, since it swaps eye sides."""

    def __init__(self, cfg: dict):
        model, aug = cfg["model"], cfg["augment"]
        self.size, self.enhance, self.mild = model["input_size"], model["enhance"], model["mild"]
        self.aug = aug
        self.ops = transforms.Compose([
            transforms.RandomResizedCrop(self.size, scale=tuple(aug["crop_scale"]), ratio=(0.9, 1.1)),
            transforms.RandomRotation(aug["rotation_deg"]),
            transforms.ColorJitter(*aug["color_jitter"]),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=tuple(aug["blur_sigma"]))],
                                   p=aug["blur_p"]),
            transforms.ToTensor(),
            transforms.Normalize(MEAN.tolist(), STD.tolist()),
        ])

    def __call__(self, crop_bgr):
        if random.random() < self.aug["low_res_p"]:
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