"""Iris segmentation with the ARGUS At-UNet: U-Net with a ResNet34 encoder on grayscale eye images."""

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from models.encoder import pick_device
from pipeline.config import load_config, resolve_path


class IrisSegmenter:
    def __init__(self, weights_path, device: str | None = None, input_size: int = 256,
                 threshold: float = 0.5, batch_size: int = 32):
        self.device = pick_device(device)
        self.input_size = input_size
        self.threshold = threshold
        self.batch_size = batch_size
        self.model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                              in_channels=1, classes=1, activation=None)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device, weights_only=True))
        self.model.to(self.device).eval()

    @classmethod
    def from_config(cls, device: str | None = None):
        cfg = load_config("segmentation")
        return cls(resolve_path(cfg["weights"]), device, cfg["input_size"], cfg["threshold"], cfg["batch_size"])

    def _prepare(self, crop: np.ndarray) -> torch.Tensor:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = cv2.resize(gray, (self.input_size, self.input_size))
        return torch.from_numpy(gray.astype(np.float32) / 255.0)[None]

    @torch.no_grad()
    def masks(self, crops: list[np.ndarray]) -> list[np.ndarray]:
        """Binary iris mask for each crop, at the crop's own resolution."""
        out = []
        for i in range(0, len(crops), self.batch_size):
            batch = crops[i:i + self.batch_size]
            x = torch.stack([self._prepare(c) for c in batch]).to(self.device)
            probs = torch.sigmoid(self.model(x)).squeeze(1).cpu().numpy()
            for crop, p in zip(batch, probs):
                small = (p > self.threshold).astype(np.uint8)
                out.append(cv2.resize(small, (crop.shape[1], crop.shape[0]),
                                      interpolation=cv2.INTER_NEAREST).astype(bool))
        return out

    @staticmethod
    def apply(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Keep iris pixels and set everything else to zero."""
        return crop * mask[..., None].astype(crop.dtype)