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
    expected = []
    candidates = []
    for item in samples(task, "valid"):
        predictions = model.predict(read_image(item.path))
        best = None
        if predictions:
            best = predictions[0]
        candidates.append(best)
        expected.append(names[item.target])

    trials = []
    best_score = -1.0
    for threshold in THRESHOLDS:
        predicted = []
        for detection in candidates:
            if detection is not None and detection.confidence > threshold:
                predicted.append(detection.label)
            else:
                predicted.append(FAILURE)
        score = float(f1_score(expected, predicted, labels=names, average="macro", zero_division=0))
        trial = {"confidence": threshold, "macro_f1": score}
        trials.append(trial)
        # The thresholds are ascending. On a tie, prefer the higher threshold.
        if score >= best_score:
            best_score = score
            selected = trial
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
    if large:
        figure_size = (11, 9.5)
        number_size = 6
        label_size = 7
        rotation = 90
    else:
        figure_size = (6, 4)
        number_size = 10
        label_size = 9
        rotation = 0

    fig, ax = plt.subplots(figsize=figure_size)
    plot = ax.imshow(matrix, cmap="Blues", vmin=0, interpolation="none")
    midpoint = matrix.max() / 2
    for (row, col), value in np.ndenumerate(matrix):
        if value or not large:
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=number_size,
                color="white" if value > midpoint else "#172b45",
            )
    ax.set_xticks(range(len(names) + 1), names + [FAILURE], rotation=rotation)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(labelsize=label_size, length=0)
    ax.set(xlabel="Prediksi", ylabel="Kelas sebenarnya", title=title)
    fig.colorbar(plot, ax=ax, fraction=0.04, pad=0.025)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_example(folder: Path, method: str, key: str, source: np.ndarray, result) -> None:
    output = folder / "examples"
    output.mkdir(exist_ok=True)
    if method == "classical":
        view = draw_classical(source, result)
    else:
        view = draw_detections(source, result)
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
            predicted = FAILURE
            confidence = None
            if method == "classical":
                predicted = result.label or FAILURE
            elif result:
                best = result[0]
                predicted = best.label
                confidence = best.confidence
            row = {
                "image": item.path.name,
                "expected": expected,
                "predicted": predicted,
                "confidence": confidence,
                "ms": duration,
            }
            rows[method].append(row)
            if predicted == expected:
                case = "correct"
            elif predicted == FAILURE:
                case = "missed"
            else:
                case = "wrong"
            previous_labels = [
                example["expected"]
                for key, example in examples[method].items()
                if key.startswith(case)
            ]
            repeated_correct_label = case == "correct" and expected in previous_labels
            if len(previous_labels) < 4 and not repeated_correct_label:
                key = f"{case}-{len(previous_labels) + 1}"
                save_example(folder, method, key, source, result)
                examples[method][key] = row
        if (index + 1) % 100 == 0:
            print(f"{task}: {index + 1}/{len(items)} test images", flush=True)

    hardware = torch.cuda.get_device_name(int(device)) if device.isdigit() else device
    summary = {"count": len(items), "device": device, "accelerator": hardware, "examples": examples}
    for method, predictions in rows.items():
        actual = [row["expected"] for row in predictions]
        predicted = [row["predicted"] for row in predictions]
        elapsed = [row["ms"] for row in predictions]
        wrong_class = 0
        for expected, label in zip(actual, predicted, strict=True):
            if label != expected and label != FAILURE:
                wrong_class += 1
        matrix = confusion_matrix(actual, predicted, labels=names + [FAILURE])[:-1]
        title = "Klasik" if method == "classical" else "YOLO"
        summary[method] = {
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_f1": float(
                f1_score(actual, predicted, labels=names, average="macro", zero_division=0)
            ),
            "mean_ms": float(np.mean(elapsed)),
            "median_ms": float(np.median(elapsed)),
            "missed": predicted.count(FAILURE),
            "wrong_class": wrong_class,
        }
        with (folder / f"{method}-predictions.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=predictions[0].keys())
            writer.writeheader()
            writer.writerows(predictions)
        with (folder / f"{method}-confusion.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["actual/predicted", *names, FAILURE])
            for name, counts in zip(names, matrix, strict=True):
                writer.writerow([name, *counts])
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
