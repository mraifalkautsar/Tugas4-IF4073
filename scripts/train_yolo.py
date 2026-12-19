"""Fine-tune COCO-pretrained YOLO11n using the official splits."""

import argparse
import shutil
from pathlib import Path
from urllib.request import urlretrieve

from src.utils.dataset import MODELS, RUNS, TASKS, samples, yolo_config

PRETRAINED_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
TRAINING = {
    "rock-paper-scissors": {"epochs": 35, "imgsz": 320, "batch": 16},
    "playing-cards": {"epochs": 40, "imgsz": 320, "batch": 32},
}


def pretrained_weights() -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    weights = RUNS / "yolo11n.pt"
    if not weights.is_file():
        temporary = weights.with_suffix(".download")
        urlretrieve(PRETRAINED_URL, temporary)
        temporary.replace(weights)
    return weights


def train(task: str, device: str, workers: int, overrides: dict) -> None:
    from ultralytics import YOLO

    for split in ("train", "valid"):
        samples(task, split)
    model = YOLO(pretrained_weights())
    settings = TRAINING[task].copy()
    settings.update(overrides)
    flip_probability = 0.0
    if task == "rock-paper-scissors":
        flip_probability = 0.5
    model.train(
        data=str(yolo_config(task)),
        project=str(RUNS / "train"),
        name=task,
        device=device,
        workers=workers,
        cache="ram",
        seed=4073,
        patience=12,
        optimizer="AdamW",
        lr0=0.002,
        mosaic=0.2,
        close_mosaic=5,
        degrees=8.0,
        translate=0.06,
        scale=0.20,
        fliplr=flip_probability,
        plots=True,
        **settings,
    )
    MODELS.mkdir(parents=True, exist_ok=True)
    weights = MODELS / f"{task}-yolo.pt"
    temporary = weights.with_suffix(".tmp")
    shutil.copyfile(model.trainer.best, temporary)
    temporary.replace(weights)
    weights.with_suffix(".json").unlink(missing_ok=True)
    shutil.copyfile(model.trainer.csv, MODELS / f"{task}-history.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    args = parser.parse_args()

    overrides = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch is not None:
        overrides["batch"] = args.batch
    if args.imgsz is not None:
        overrides["imgsz"] = args.imgsz
    workers = args.workers
    if workers is None:
        workers = 2 if args.task == "playing-cards" else 4
    train(args.task, args.device, workers, overrides)


if __name__ == "__main__":
    main()
