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
    class_count = len(config["names"])
    items = []
    observed_counts = Counter()
    for path in sorted((folder / "images").iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = folder / "labels" / f"{path.stem}.txt"
        fields = label_path.read_text().split()
        if len(fields) != 5:
            raise ValueError(f"Expected exactly one YOLO annotation for {path.name}")
        target = int(fields[0])
        box = [float(value) for value in fields[1:]]
        _, _, width, height = box
        valid_class = 0 <= target < class_count
        valid_box = all(0 <= coordinate <= 1 for coordinate in box)
        if not valid_class or not valid_box or width <= 0 or height <= 0:
            raise ValueError(f"Invalid YOLO annotation for {path.name}")
        items.append(Sample(path, target))
        observed_counts[target] += 1

    split_index = SPLITS.index(split)
    samples_per_class = TASKS[task][split_index]
    expected_counts = dict.fromkeys(range(class_count), samples_per_class)
    if observed_counts != expected_counts:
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
