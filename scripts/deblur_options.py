"""Compares cleanup options on the same real blurry eye pictures from the connected run.

Rows: the eye picture as taken, GoPro NAFNet (kept for comparison), SCUNet real-world denoising
at the picture's real size, and SCUNet on the eye enlarged 2x. SCUNet uses the faithful PSNR
weights, not the GAN weights, so it cleans noise without inventing texture. Sharpness and color
change are reported per option; a large color change means the option broke the picture.

SCUNet (Zhang et al., Machine Intelligence Research 2023, Apache-2.0) is loaded from its own
clone, outside this repo.

Example: python -m scripts.deblur_options
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.data import experiments_config
from models.nafnet import Deblurrer
from pipeline.config import load_config, resolve_path
from reporting.deblur_section import CAPTION_H, SHOWN, TILE, letterbox, run_captures, sharpness
from scripts.restore_sheets import GAP, add_row_labels

SCUNET_CODE = Path("~/argus-tools/SCUNet/models/network_scunet.py").expanduser()
SCUNET_WEIGHTS = Path("~/argus-models/scunet/scunet_color_real_psnr.pth").expanduser()
BLACK = (0, 0, 0)


class SCUNetDenoiser:
    """SCUNet real-world denoiser for BGR images of any size."""

    def __init__(self, device: str = "cpu"):
        spec = importlib.util.spec_from_file_location("scunet_network", SCUNET_CODE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.device = torch.device(device)
        self.net = module.SCUNet(in_nc=3, config=[4, 4, 4, 4, 4, 4, 4], dim=64)
        self.net.load_state_dict(torch.load(SCUNET_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
        self.net.eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device)
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (64 - w % 64) % 64, 0, (64 - h % 64) % 64), mode="replicate")
        y = self.net(x)[..., :h, :w].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor((y * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def enlarge(bgr: np.ndarray, scale: int) -> np.ndarray:
    return cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else bgr


def color_change(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute pixel change at the original size; large values mean a broken output."""
    b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def main():
    live = load_config("live")
    if live.get("threads"):
        torch.set_num_threads(live["threads"])
    gopro = Deblurrer(resolve_path(experiments_config()["enhancement"]["nafnet_weights"]), live["device"])
    scunet = SCUNetDenoiser(live["device"])
    options = [("GoPro NAFNet", gopro, 1), ("SCUNet, real size", scunet, 1), ("SCUNet, eye enlarged 2x", scunet, 2)]

    caps = run_captures(resolve_path("outputs/runs"))
    blurry = caps[caps["sharpness"] < caps["sharpness"].median()]
    picks = blurry.sort_values("sharpness").drop_duplicates(["run", "person"]).head(SHOWN)

    rows_img = [[] for _ in range(len(options) + 1)]
    stats = []
    for r in picks.itertuples():
        img = cv2.imread(str(r.path))
        rows_img[0].append(letterbox(img))
        for i, (name, model, scale) in enumerate(options, start=1):
            out = model(enlarge(img, scale))
            rows_img[i].append(letterbox(out))
            back = cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
            stats.append({"option": name, "sharpness_before": sharpness(img), "sharpness_after": sharpness(back),
                          "color_change": color_change(img, out)})

    width = TILE * len(picks)
    gap = np.full((GAP, width, 3), 255, np.uint8)
    caption = np.full((CAPTION_H, width, 3), 255, np.uint8)
    for i, r in enumerate(picks.itertuples()):
        cv2.putText(caption, f"{r.run} {r.person.replace('person_', 'p')}", (i * TILE + 4, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, BLACK, 1, cv2.LINE_AA)
    parts = []
    for row in rows_img:
        parts += [np.hstack(row), gap]
    grid = np.vstack(parts[:-1] + [caption])
    labels = [["Eye picture from video", "(blurry, as taken)"], ["GoPro NAFNet", "(motion deblur)"],
              ["SCUNet", "(real size)"], ["SCUNet", "(eye enlarged 2x)"]]
    out_dir = resolve_path("outputs/experiments/restore")
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "deblur_options.png"), add_row_labels(grid, labels, TILE))

    table = pd.DataFrame(stats).groupby("option", sort=False)[["sharpness_before", "sharpness_after", "color_change"]].median().round(1)
    table.to_csv(out_dir / "deblur_options.csv")
    print(table.to_string())
    print(f"Saved {out_dir / 'deblur_options.png'}")


if __name__ == "__main__":
    main()