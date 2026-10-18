"""Turns an eye crop into model input. Shared by training, evaluation, and live use."""

import cv2
import numpy as np
import torch

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def enhance_resize(crop_bgr: np.ndarray, size: int, mode: str = "none", mild: dict | None = None) -> np.ndarray:
    """Resize to the model input size, then apply the optional mild sharpening."""
    interp = cv2.INTER_AREA if crop_bgr.shape[1] > size else cv2.INTER_CUBIC
    image = cv2.resize(crop_bgr, (size, size), interpolation=interp)
    if mode == "none":
        return image
    if mode == "mild":
        blurred = cv2.GaussianBlur(image, (0, 0), mild["sigma"])
        return cv2.addWeighted(image, 1 + mild["amount"], blurred, -mild["amount"], 0)
    raise ValueError(f"Unknown enhance mode: {mode}")


def to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy())


def prepare(crop_bgr: np.ndarray, settings: dict) -> torch.Tensor:
    image = enhance_resize(crop_bgr, settings["input_size"], settings["enhance"], settings.get("mild"))
    return to_tensor(image)