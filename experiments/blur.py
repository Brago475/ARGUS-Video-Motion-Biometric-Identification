"""Linear motion blur used to simulate faster movement."""

import cv2
import numpy as np


def motion_kernel(length: float, angle_deg: float) -> np.ndarray | None:
    n = int(round(length))
    if n < 2:
        return None
    n += 1 - n % 2  # odd size keeps the image centered
    kernel = np.zeros((n, n), np.float32)
    kernel[n // 2, :] = 1.0
    rotation = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (n, n))
    total = kernel.sum()
    return kernel / total if total > 0 else None


def motion_blur(image: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    kernel = motion_kernel(length, angle_deg)
    if kernel is None:
        return image
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT)