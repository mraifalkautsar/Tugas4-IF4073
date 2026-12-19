"""Draw recognition output independently of inference and its timing."""

import cv2
import numpy as np

from src.recognition.classical import ClassicalResult
from src.recognition.yolo import Detection

GREEN = (94, 213, 74)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    canvas = image.copy()
    scale = max(0.48, max(image.shape[:2]) / 1000 * 0.80)
    line = max(1, round(scale * 2))
    # Draw the highest-confidence detection last so it remains legible.
    for item in reversed(detections):
        x1, y1, x2, y2 = item.box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), GREEN, line + 1)
        text = f"{item.label}  {item.confidence:.1%}"
        (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, line)
        left = max(0, min(x1, canvas.shape[1] - width - 8))
        top = max(0, y1 - height - baseline - 6)
        cv2.rectangle(
            canvas, (left, top), (left + width + 8, top + height + baseline + 6), GREEN, -1
        )
        cv2.putText(
            canvas,
            text,
            (left + 4, top + height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (15, 24, 16),
            line,
            cv2.LINE_AA,
        )
    return canvas


def draw_classical(image: np.ndarray, result: ClassicalResult) -> np.ndarray:
    canvas = image.copy()
    if result.box is not None:
        cv2.polylines(canvas, [result.box], True, GREEN, max(2, max(image.shape[:2]) // 300))
    return canvas
