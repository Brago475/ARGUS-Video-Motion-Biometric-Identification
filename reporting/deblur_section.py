"""Deblur section of the full report: GoPro NAFNet on real blurry eye pictures from the connected run.

Eye pictures taken from video are often blurry because people walk past a camera that is not in
front of them. GoPro NAFNet cleans those up before the ResNet scan; sharp pictures skip it. Only
pictures below the median sharpness are shown, each deblurred at its real size.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from experiments.data import experiments_config
from models.nafnet import Deblurrer
from pipeline.config import load_config, resolve_path
from scripts.restore_sheets import GAP, add_row_labels

TILE = 150
SHOWN = 8
CAPTION_H = 40
BLACK = (0, 0, 0)


def sharpness(bgr: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def letterbox(bgr: np.ndarray, size: int = TILE) -> np.ndarray:
    """Same enlargement for before and after, aspect kept, so only the deblur differs."""
    h, w = bgr.shape[:2]
    s = size / max(h, w)
    img = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_CUBIC)
    out = np.full((size, size, 3), 255, np.uint8)
    y, x = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def run_captures(runs_root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(runs_root.glob("*/captures/person_*/*.png")):
        img = cv2.imread(str(p))
        if img is not None:
            rows.append({"path": p, "run": p.parents[2].name, "person": p.parent.name, "sharpness": sharpness(img)})
    return pd.DataFrame(rows)


def deblur_examples(blurry: pd.DataFrame, gopro: Deblurrer, out: Path) -> pd.DataFrame:
    picks = blurry.sort_values("sharpness").drop_duplicates(["run", "person"]).head(SHOWN)
    before, after, caps, rows = [], [], [], []
    for r in picks.itertuples():
        img = cv2.imread(str(r.path))
        clean = gopro(img)
        before.append(letterbox(img))
        after.append(letterbox(clean))
        caps.append((f"{r.run} {r.person.replace('person_', 'p')}", f"{sharpness(img):.0f} to {sharpness(clean):.0f}"))
        rows.append({"Run": r.run, "Person": r.person, "Size (px)": f"{img.shape[1]}x{img.shape[0]}",
                     "Sharpness before": round(sharpness(img), 1), "Sharpness after GoPro": round(sharpness(clean), 1)})
    width = TILE * len(before)
    caption = np.full((CAPTION_H, width, 3), 255, np.uint8)
    for i, (a, b) in enumerate(caps):
        cv2.putText(caption, a, (i * TILE + 4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, BLACK, 1, cv2.LINE_AA)
        cv2.putText(caption, "sharp " + b, (i * TILE + 4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.38, BLACK, 1, cv2.LINE_AA)
    grid = np.vstack([np.hstack(before), np.full((GAP, width, 3), 255, np.uint8), np.hstack(after), caption])
    sheet = add_row_labels(grid, [["Eye picture from video", "(blurry, as taken)"],
                                  ["After GoPro NAFNet", "(before the ResNet scan)"]], TILE)
    cv2.imwrite(str(out), sheet)
    return pd.DataFrame(rows)


def deblur_section(nb, sec, ctx):
    caps = run_captures(resolve_path("outputs/runs"))
    if caps.empty:
        raise FileNotFoundError("no eye pictures under outputs/runs/*/captures")
    line = caps["sharpness"].median()
    blurry = caps[caps["sharpness"] < line]

    live = load_config("live")
    gopro = Deblurrer(resolve_path(experiments_config()["enhancement"]["nafnet_weights"]), live["device"], live["threads"])
    sheet = ctx["tmp"] / "deblur_real.png"
    table = deblur_examples(blurry, gopro, sheet)

    nb.markdown(sec("Phase 5: deblurring blurry eye pictures before the ResNet scan") + f"""
**Why:** people walk past the camera, and the camera is not in front of their faces, so many eye
pictures taken from the video come out blurry or noisy. **GoPro NAFNet** (the official NAFNet release,
Chen et al., ECCV 2022, github.com/megvii-research/NAFNet) deblurs and denoises those pictures **before**
the ResNet50 + ArcFace scan. Sharp pictures do not need it and skip this step.

**Below:** real eye pictures kept by the connected run, from the blurry half
({len(blurry)} of {len(caps)} pictures, sharpness under {line:.0f}), one per person. GoPro runs on each
picture at its real size; both rows are enlarged the same way for viewing.

*We also fine-tuned our own version of the network on ARGUS eye pictures. It stayed safe but sharpened
less than GoPro, so ARGUS uses GoPro NAFNet as is.*""")
    nb.image(sheet, "Real blurry eye pictures, before and after GoPro NAFNet", 1400)
    nb.table(table, "Sharpness before and after (higher is sharper)")