"""Evaluate both methods on additional videos, separately from the official test."""

import argparse
import csv
import json
from collections import Counter
from time import perf_counter

import cv2
from threadpoolctl import threadpool_limits

from scripts.extra_media import CONDITIONS, EXTRAS
from src.recognition.classical import ClassicalRecognizer
from src.recognition.drawing import draw_detections
from src.recognition.yolo import YoloRecognizer
from src.utils.dataset import ROOT, TASKS


def run(task: str, device: str) -> None:
    classical = ClassicalRecognizer(task)
    yolo = YoloRecognizer(task, device)
    report = ROOT / "out" / "extra"
    report.mkdir(parents=True, exist_ok=True)
    video = EXTRAS / f"{task}.mp4"
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise OSError(f"Cannot open {video}")
    totals = {name: {method: Counter() for method in ("classical", "yolo")} for name in CONDITIONS}
    saved_cases = set()
    rows = []

    try:
        # Loading the classifiers also loads numerical libraries. Limit them here.
        with threadpool_limits(limits=2), video.with_suffix(".csv").open(newline="") as file:
            for row in csv.DictReader(file):
                read, image = capture.read()
                if not read:
                    raise ValueError(f"Video ended early at frame {row['frame']}")
                expected, condition = row["expected"], row["condition"]
                classic_label = classical.predict(image).label
                start = perf_counter()
                detections = yolo.predict(image)
                ms = (perf_counter() - start) * 1000
                best = detections[0] if detections else None
                yolo_label = best.label if best else None
                for method, label in (("classical", classic_label), ("yolo", yolo_label)):
                    status = (
                        "correct" if label == expected else "missed" if label is None else "wrong"
                    )
                    totals[condition][method][status] += 1
                    if method == "yolo" and (condition, status) not in saved_cases:
                        name = f"{task}-{condition}-{status}.jpg"
                        cv2.imwrite(str(report / name), draw_detections(image, detections))
                        saved_cases.add((condition, status))
                rows.append(
                    row
                    | {
                        "classical": classic_label,
                        "yolo": yolo_label,
                        "confidence": best.confidence if best else None,
                        "yolo_ms": ms,
                    }
                )
        if capture.read()[0]:
            raise ValueError(f"Video contains unlabeled frames: {video}")
    finally:
        capture.release()
    if len(rows) < 2:
        raise ValueError(f"Expected at least two frames in {video}")
    ms = sum(row["yolo_ms"] for row in rows[1:]) / (len(rows) - 1)
    summary = {"frames": len(rows), "conditions": totals, "device": device, "mean_yolo_ms": ms}
    (report / f"{task}.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (report / f"{task}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.task, args.device)


if __name__ == "__main__":
    main()
