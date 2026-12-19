"""Read the official split and class definitions."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "IF4073-Tugas4-Dataset"
MODELS = ROOT / "out" / "models"
RUNS = ROOT / "out" / "runs"
TASKS = {
    "rock-paper-scissors": (161, 46, 23),
    "playing-cards": (70, 20, 10),
}
SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    target: int


def dataset_config(task: str) -> dict:
    folder = DATA / task
    config = yaml.safe_load((folder / "data.yaml").read_text())
    config["path"] = str(folder)
    return config


def yolo_config(task: str) -> Path:
    path = RUNS / f"{task}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dataset_config(task), sort_keys=False))
    return path


def samples(task: str, split: str) -> list[Sample]:
    config = dataset_config(task)
    folder = Path(config["path"]) / split
    items = []
    for path in sorted((folder / "images").iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = (folder / "labels" / f"{path.stem}.txt").read_text().split()
        if len(label) != 5:
            raise ValueError(f"Expected exactly one YOLO annotation for {path.name}")
        target = int(label[0])
        box = [float(value) for value in label[1:]]
        if (
            not 0 <= target < len(config["names"])
            or not all(0 <= x <= 1 for x in box)
            or min(box[2:]) <= 0
        ):
            raise ValueError(f"Invalid YOLO annotation for {path.name}")
        items.append(Sample(path, target))

    count = TASKS[task][SPLITS.index(split)]
    expected = {index: count for index in range(len(config["names"]))}
    if Counter(item.target for item in items) != expected:
        raise ValueError(f"Unexpected class counts in {folder}")
    return items


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, np.uint8)
    if not data.size:
        raise ValueError(f"Berkas citra kosong: {path}")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image
