"""Person detection with YOLOX (ONNX export of the official Megvii weights)."""

import cv2
import numpy as np
import onnxruntime as ort

PERSON_CLASS = 0
STRIDES = (8, 16, 32)


class PersonDetector:
    def __init__(self, weights, input_size: int = 640, min_score: float = 0.1,
                 nms_iou: float = 0.45, threads: int = 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(weights), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = input_size
        self.min_score = min_score
        self.nms_iou = nms_iou
        self.grids, self.strides = self._grids(input_size)

    @staticmethod
    def _grids(size: int):
        grids, strides = [], []
        for s in STRIDES:
            n = size // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def _preprocess(self, image: np.ndarray):
        h, w = image.shape[:2]
        ratio = min(self.size / h, self.size / w)
        resized = cv2.resize(image, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR)
        padded = np.full((self.size, self.size, 3), 114, np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        return padded.transpose(2, 0, 1)[None].astype(np.float32), ratio

    def detect(self, image: np.ndarray) -> np.ndarray:
        """Rows of x1, y1, x2, y2, score for each person, in frame pixels."""
        blob, ratio = self._preprocess(image)
        out = self.session.run(None, {self.input_name: blob})[0][0]
        centers = (out[:, :2] + self.grids) * self.strides
        sizes = np.exp(out[:, 2:4]) * self.strides
        scores = out[:, 4] * out[:, 5 + PERSON_CLASS]
        keep = scores >= self.min_score
        if not keep.any():
            return np.zeros((0, 5), np.float32)
        centers, sizes, scores = centers[keep], sizes[keep], scores[keep]
        boxes = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1) / ratio
        h, w = image.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.min_score, self.nms_iou)
        idx = np.array(idx).reshape(-1)
        return np.concatenate([boxes[idx], scores[idx, None]], axis=1).astype(np.float32)