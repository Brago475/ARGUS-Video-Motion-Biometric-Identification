"""Runs the At-UNet on saved eye pictures with a few input changes and prints how much iris it finds.

Run: python scripts/seg_probe.py <eye.png> [<eye.png> ...]
Diameters are in the saved picture's pixels; only the comparison between rows matters.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.segmenter import IrisSegmenter  # noqa: E402

PADS = (0.25, 0.5)
LOW = 0.3


def clahe(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def gamma(gray: np.ndarray, g: float) -> np.ndarray:
    lut = ((np.arange(256) / 255.0) ** g * 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def padded(gray: np.ndarray, ratio: float) -> np.ndarray:
    p = int(round(gray.shape[1] * ratio))
    return cv2.copyMakeBorder(gray, p, p, p, p, cv2.BORDER_REPLICATE)


@torch.no_grad()
def probs(seg: IrisSegmenter, gray: np.ndarray) -> np.ndarray:
    x = seg._prepare(gray)[None].to(seg.device)
    return torch.sigmoid(seg.model(x))[0, 0].cpu().numpy()


def diameter(p: np.ndarray, threshold: float, shape: tuple[int, int]) -> float:
    """Equivalent iris diameter in the input picture's pixels."""
    area = float((p > threshold).mean()) * shape[0] * shape[1]
    return 2 * np.sqrt(area / np.pi)


def main(paths: list[str]) -> None:
    seg = IrisSegmenter.from_config()
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            print(f"Can't read {path}")
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variants = [("as is", gray), ("clahe", clahe(gray)), ("equalize", cv2.equalizeHist(gray)),
                    ("brighter", gamma(gray, 0.6)), ("darker", gamma(gray, 1.5))]
        variants += [(f"pad {int(r * 100)}%", padded(gray, r)) for r in PADS]
        print(f"\n{Path(path).name}  ({gray.shape[1]} x {gray.shape[0]})")
        print(f"{'input':<12}{'max prob':>10}{'iris @0.5':>12}{'iris @' + str(LOW):>12}")
        for name, g in variants:
            p = probs(seg, g)
            print(f"{name:<12}{p.max():>10.2f}{diameter(p, 0.5, g.shape):>12.1f}{diameter(p, LOW, g.shape):>12.1f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Give one or more eye pictures")
    main(sys.argv[1:])