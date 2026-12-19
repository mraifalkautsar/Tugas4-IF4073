"""Load the task-specific detector and return predictions from pixels."""

import json
from dataclasses import dataclass

import cv2
import numpy as np

from src.utils.dataset import MODELS

NMS_IOU = 0.70


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]


class YoloRecognizer:
    def __init__(self, task: str, device: str = "cpu", *, calibration: bool = False):
        import torch

        # Ultralytics changes global thread counts at import and first prediction.
        cv_threads = cv2.getNumThreads()
        from ultralytics import YOLO

        cv2.setNumThreads(cv_threads)

        stem = MODELS / f"{task}-yolo"
        weights = stem.with_suffix(".pt")
        if not weights.is_file():
            raise FileNotFoundError(f"Bobot YOLO belum tersedia: {weights}")
        self.model = YOLO(weights)
        if calibration:
            self.settings = {
                "imgsz": self.model.ckpt["train_args"]["imgsz"],
                "confidence": 0.01,
                "iou": NMS_IOU,
            }
        else:
            self.settings = json.loads(stem.with_suffix(".json").read_text())
        self.device = device
        # Initialize the lazy prediction backend outside the per-image timer.
        size = self.settings["imgsz"]
        self.predict(np.zeros((size, size, 3), dtype=np.uint8))
        if device == "cpu":
            torch.set_num_threads(2)

    def predict(self, image: np.ndarray, *, confidence: float | None = None) -> list[Detection]:
        threshold = self.settings["confidence"] if confidence is None else confidence
        result = self.model.predict(
            image,
            imgsz=self.settings["imgsz"],
            device=self.device,
            conf=threshold,
            iou=self.settings["iou"],
            verbose=False,
        )[0]
        boxes = result.boxes.data.cpu().numpy()
        detections = [
            Detection(
                result.names[int(label)],
                float(score),
                tuple(round(value) for value in (x1, y1, x2, y2)),
            )
            for x1, y1, x2, y2, score, label in boxes
        ]
        return sorted(detections, key=lambda item: item.confidence, reverse=True)
