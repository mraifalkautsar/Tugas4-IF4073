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
    if is_card:
        if source.shape[2] == 4:
            return source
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
    original_height, original_width = item.shape[:2]
    progress = index / (FRAMES_PER_SCENE - 1)
    x = width / 2
    y = height / 2
    target_height = 275 if is_card else 330
    scale = target_height / original_height
    angle = 0
    if condition == "jauh":
        scale *= 0.46
    if condition == "miring":
        angle = 42 + 12 * progress
    if condition == "gerak":
        x += 118 * (2 * progress - 1)
        y += 30 * sin(pi * progress)
        angle = 16 * sin(2 * pi * progress)

    center_x = original_width / 2
    center_y = original_height / 2
    transform = cv2.getRotationMatrix2D((center_x, center_y), angle, scale)
    transform[0, 2] += x - center_x
    transform[1, 2] += y - center_y
    rgb = item[:, :, :3].astype(np.float32)
    alpha = item[:, :, 3].astype(np.float32) / 255
    # Premultiply the colors so interpolation across the cutout edge stays correct.
    premultiplied_rgb = rgb * alpha[:, :, None]
    rgba = np.dstack((premultiplied_rgb, alpha))
    foreground = cv2.warpAffine(rgba, transform, FRAME_SIZE)
    background_color = (108, 100, 82) if is_card else (172, 175, 176)
    background = np.full((height, width, 3), background_color, np.float32)
    if condition == "berpola":
        for row in range(0, height, 32):
            for column in range(0, width, 48):
                tile_index = row // 32 + column // 48
                color = (57, 91, 121)
                if tile_index % 2:
                    color = (112, 159, 165)
                background[row : row + 32, column : column + 48] = color

    foreground_rgb = foreground[:, :, :3]
    foreground_alpha = foreground[:, :, 3:4]
    frame = (background * (1 - foreground_alpha) + foreground_rgb).astype(np.uint8)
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
    paths = []
    for path in sorted(source.glob("*.png")):
        # Card filenames have only a class label, such as KH or 10D.
        # Gesture filenames include a source number after a hyphen.
        source_is_card = "-" not in path.stem
        if source_is_card == is_card:
            paths.append(path)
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
