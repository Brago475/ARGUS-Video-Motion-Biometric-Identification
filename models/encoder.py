"""Turns eye crops into embeddings with a trained or legacy model."""

import cv2
import numpy as np
import torch

from models.embedder import EyeEmbedder, LegacyCasiaEmbedder
from models.preprocess import prepare


def pick_device(device: str | None = None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


class Encoder:
    def __init__(self, model, prepare_fn, device, batch_size: int = 64,
                 threshold: float | None = None, settings: dict | None = None):
        self.model = model.to(device).eval()
        self.prepare = prepare_fn
        self.device = device
        self.batch_size = batch_size
        self.threshold = threshold      # decision threshold chosen on validation data
        self.settings = settings or {}

    @classmethod
    def from_model(cls, model, settings: dict, device, batch_size: int = 64):
        return cls(model, lambda crop: prepare(crop, settings), device, batch_size, settings=settings)

    @classmethod
    def from_checkpoint(cls, path, device: str | None = None, batch_size: int = 64):
        device = pick_device(device)
        ckpt = torch.load(path, map_location=device, weights_only=True)
        settings = ckpt["settings"]
        model = EyeEmbedder(settings["embedding_dim"], pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, lambda crop: prepare(crop, settings), device, batch_size,
                   ckpt.get("threshold"), settings)

    @classmethod
    def from_legacy(cls, path, device: str | None = None, batch_size: int = 64, input_size: int = 224):
        """Load the first project's CASIA model, with its grayscale 224 px preprocessing."""
        device = pick_device(device)
        model = LegacyCasiaEmbedder()
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))

        def prepare_gray(crop):
            gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (input_size, input_size))
            return torch.from_numpy(gray.astype(np.float32) / 255.0)[None]

        return cls(model, prepare_gray, device, batch_size, settings={"legacy": True})

    @torch.no_grad()
    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(crops), self.batch_size):
            batch = torch.stack([self.prepare(c) for c in crops[i:i + self.batch_size]]).to(self.device)
            out.append(self.model(batch).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)