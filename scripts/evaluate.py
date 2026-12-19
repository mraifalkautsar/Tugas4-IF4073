"""Calibrate on validation and run final recognition and detection evaluation."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from src.recognition.classical import ClassicalRecognizer
from src.recognition.drawing import draw_classical, draw_detections
from src.recognition.yolo import NMS_IOU, YoloRecognizer
from src.utils.dataset import (
    MODELS,
    ROOT,
    RUNS,
    TASKS,
    dataset_config,
    read_image,
    samples,
    yolo_config,
)

FAILURE = "Gagal"
THRESHOLDS = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75)


def calibrate(task: str, device: str) -> dict:
    model = YoloRecognizer(task, device, calibration=True)
    names = dataset_config(task)["names"]
    expected, candidates = [], []
    for item in samples(task, "valid"):
        predictions = model.predict(read_image(item.path))
        candidates.append(predictions[0] if predictions else None)
        expected.append(names[item.target])

    trials = []
    for threshold in THRESHOLDS:
        predicted = [
            item.label if item and item.confidence > threshold else FAILURE for item in candidates
        ]
        score = f1_score(expected, predicted, labels=names, average="macro", zero_division=0)
        trials.append({"confidence": threshold, "macro_f1": float(score)})
    selected = max(trials, key=lambda item: (item["macro_f1"], item["confidence"]))
    settings = {
        "imgsz": model.settings["imgsz"],
        "confidence": selected["confidence"],
        "iou": NMS_IOU,
        "validation_macro_f1": selected["macro_f1"],
        "validation_size": len(expected),
        "trials": trials,
    }
    (MODELS / f"{task}-yolo.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"{task} YOLO validation: {selected}", flush=True)
    return settings


def plot_matrix(matrix: np.ndarray, names: list[str], output: Path, title: str) -> None:
    large = len(names) > 10
    fig, ax = plt.subplots(figsize=(11, 9.5) if large else (6, 4))
    plot = ax.imshow(matrix, cmap="Blues", vmin=0, interpolation="none")
    for (row, col), value in np.ndenumerate(matrix):
        if value or not large:
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=6 if large else 10,
                color="white" if value > matrix.max() / 2 else "#172b45",
            )
    ax.set_xticks(range(len(names) + 1), names + [FAILURE], rotation=90 if large else 0)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(labelsize=7 if large else 9, length=0)
    ax.set(xlabel="Prediksi", ylabel="Kelas sebenarnya", title=title)
    fig.colorbar(plot, ax=ax, fraction=0.04, pad=0.025)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_example(folder: Path, method: str, key: str, source: np.ndarray, result) -> None:
    output = folder / "examples"
    output.mkdir(exist_ok=True)
    view = (
        draw_classical(source, result) if method == "classical" else draw_detections(source, result)
    )
    cv2.imwrite(str(output / f"{method}-{key}-input.jpg"), source)
    cv2.imwrite(str(output / f"{method}-{key}-output.jpg"), view)
    if method == "classical":
        cv2.imwrite(str(output / f"{method}-{key}-intermediate.jpg"), result.intermediate)


def evaluate(task: str, device: str, destination: Path) -> None:
    import torch

    folder = destination / task
    folder.mkdir(parents=True, exist_ok=True)
    names = dataset_config(task)["names"]
    items = samples(task, "test")
    detectors = {"classical": ClassicalRecognizer(task), "yolo": YoloRecognizer(task, device)}
    rows = {method: [] for method in detectors}
    examples = {method: {} for method in detectors}
    elapsed = {method: [] for method in detectors}

    # Exercise every inference stage, including feature extraction and the classifier.
    warmup = read_image(samples(task, "train")[0].path)
    for model in detectors.values():
        for _ in range(5):
            model.predict(warmup)
    # Draw examples from across classes even when the filenames are grouped by class.
    np.random.default_rng(4073).shuffle(items)
    for index, item in enumerate(items):
        source = read_image(item.path)
        expected = names[item.target]
        methods = list(detectors)
        if index % 2:
            methods.reverse()
        for method in methods:
            start = perf_counter()
            result = detectors[method].predict(source)
            duration = 1000 * (perf_counter() - start)
            if method == "classical":
                predicted, confidence = (result.label or FAILURE), None
            else:
                predicted, confidence = (
                    (result[0].label, result[0].confidence) if result else (FAILURE, None)
                )
            elapsed[method].append(duration)
            row = {
                "image": item.path.name,
                "expected": expected,
                "predicted": predicted,
                "confidence": confidence,
                "ms": duration,
            }
            rows[method].append(row)
            case = (
                "correct"
                if predicted == expected
                else "missed"
                if predicted == FAILURE
                else "wrong"
            )
            taken = [r["expected"] for key, r in examples[method].items() if key.startswith(case)]
            if len(taken) < 4 and (expected not in taken or case != "correct"):
                key = f"{case}-{len(taken) + 1}"
                save_example(folder, method, key, source, result)
                examples[method][key] = row
        if (index + 1) % 100 == 0:
            print(f"{task}: {index + 1}/{len(items)} test images", flush=True)

    hardware = torch.cuda.get_device_name(int(device)) if device.isdigit() else device
    summary = {"count": len(items), "device": device, "accelerator": hardware, "examples": examples}
    for method, predictions in rows.items():
        actual = [row["expected"] for row in predictions]
        predicted = [row["predicted"] for row in predictions]
        matrix = confusion_matrix(actual, predicted, labels=names + [FAILURE])[:-1]
        title = "Klasik" if method == "classical" else "YOLO"
        summary[method] = {
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(
                f1_score(actual, predicted, labels=names, average="macro", zero_division=0)
            ),
            "mean_ms": float(np.mean(elapsed[method])),
            "median_ms": float(np.median(elapsed[method])),
            "missed": predicted.count(FAILURE),
            "wrong_class": sum(
                a != p and p != FAILURE for a, p in zip(actual, predicted, strict=True)
            ),
        }
        with (folder / f"{method}-predictions.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
            writer.writeheader()
            writer.writerows(predictions)
        with (folder / f"{method}-confusion.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["actual/predicted", *names, FAILURE])
            writer.writerows([name, *counts] for name, counts in zip(names, matrix, strict=True))
        plot_matrix(matrix, names, folder / f"{method}-confusion.png", title)

    detector = detectors["yolo"]
    metrics = detector.model.val(
        data=str(yolo_config(task)),
        split="test",
        imgsz=detector.settings["imgsz"],
        device=device,
        workers=2,
        batch=16,
        conf=0.001,
        iou=NMS_IOU,
        project=str(RUNS / "detection"),
        name=task,
        plots=False,
    )
    summary["yolo"].update(map50=float(metrics.box.map50), map50_95=float(metrics.box.map))
    (folder / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in detectors}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "out" / "results")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate-only", action="store_true")
    mode.add_argument("--skip-calibration", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    import torch

    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if not args.skip_calibration:
            calibrate(args.task, args.device)
        if not args.calibrate_only:
            evaluate(args.task, args.device, args.output)


if __name__ == "__main__":
    main()
