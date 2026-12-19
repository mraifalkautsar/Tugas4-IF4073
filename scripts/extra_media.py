"""Build repeatable videos from independent gesture renders and card artwork."""

import csv
from math import pi, sin
from pathlib import Path

import cv2
import numpy as np

from src.utils.dataset import ROOT, TASKS

EXTRAS = ROOT / "dataset" / "extras"
FRAME_SIZE = (640, 480)
FPS = 15
FRAMES_PER_SCENE = 12
CONDITIONS = ("normal", "redup", "miring", "jauh", "berpola", "gerak")


def cutout(path: Path, is_card: bool) -> np.ndarray:
    source = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if source is None:
        raise FileNotFoundError(path)
    if source.shape[2] == 4 and is_card:
        return source
    if is_card:
        return cv2.cvtColor(source, cv2.COLOR_BGR2BGRA)
    source = source[:, :, :3]
    # The licensed synthetic gesture stills have a light, neutral backdrop.
    saturation = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)[:, :, 1]
    mask = cv2.inRange(saturation, 38, 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    alpha = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(alpha, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return np.dstack((source, cv2.GaussianBlur(alpha, (3, 3), 0.6)))


def frame_for(item: np.ndarray, condition: str, index: int, is_card: bool) -> np.ndarray:
    width, height = FRAME_SIZE
    progress = index / (FRAMES_PER_SCENE - 1)
    x, y = width / 2, height / 2
    scale = (275 if is_card else 330) / item.shape[0]
    angle = 0
    if condition == "jauh":
        scale *= 0.46
    if condition == "miring":
        angle = 42 + 12 * progress
    if condition == "gerak":
        x += 118 * (2 * progress - 1)
        y += 30 * sin(pi * progress)
        angle = 16 * sin(2 * pi * progress)

    transform = cv2.getRotationMatrix2D((item.shape[1] / 2, item.shape[0] / 2), angle, scale)
    transform[:, 2] += [x - item.shape[1] / 2, y - item.shape[0] / 2]
    rgb = item[:, :, :3].astype(np.float32)
    alpha = item[:, :, 3].astype(np.float32) / 255
    rgba = np.dstack((rgb * alpha[:, :, None], alpha))
    fg = cv2.warpAffine(rgba, transform, FRAME_SIZE)
    background = np.full(
        (height, width, 3), (108, 100, 82) if is_card else (172, 175, 176), np.float32
    )
    if condition == "berpola":
        for row in range(0, height, 32):
            for column in range(0, width, 48):
                color = (112, 159, 165) if (row // 32 + column // 48) % 2 else (57, 91, 121)
                background[row : row + 32, column : column + 48] = color

    frame = (background * (1 - fg[:, :, 3:4]) + fg[:, :, :3]).astype(np.uint8)
    if condition == "redup":
        frame = np.clip(frame.astype(np.float32) * 0.38 + 8, 0, 255).astype(np.uint8)
    if condition == "gerak":
        kernel = np.zeros((15, 15), np.float32)
        kernel[7] = 1 / 15
        frame = cv2.filter2D(frame, -1, kernel)
    return frame


def build(task: str) -> None:
    is_card = task == "playing-cards"
    source = EXTRAS / "sources"
    paths = sorted(path for path in source.glob("*.png") if ("-" not in path.stem) == is_card)
    video = EXTRAS / f"{task}.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, FRAME_SIZE)
    if not writer.isOpened():
        raise OSError(f"Cannot create {video}")
    labels = []
    try:
        for path in paths:
            item = cutout(path, is_card)
            expected = path.stem if is_card else path.stem.split("-")[0]
            for condition in CONDITIONS:
                for frame in range(FRAMES_PER_SCENE):
                    image = frame_for(item, condition, frame, is_card)
                    writer.write(image)
                    labels.append((len(labels), path.name, expected, condition))
    finally:
        writer.release()
    with video.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "source", "expected", "condition"])
        writer.writerows(labels)
    print(f"{video.name}: {len(labels)} frames, {len(paths)} sources")


if __name__ == "__main__":
    cv2.setNumThreads(2)
    for name in TASKS:
        build(name)
