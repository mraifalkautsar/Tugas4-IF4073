"""Fit on train, then choose hyperparameters using macro F1 on valid."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from math import ceil

import cv2
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import f1_score
from sklearn.svm import SVC, LinearSVC
from threadpoolctl import threadpool_limits

from src.recognition.classical import (
    SIFT_CLUSTERS,
    CardFeatures,
    GestureFeatures,
    gesture_vector,
)
from src.utils.dataset import MODELS, TASKS, Sample, dataset_config, read_image, samples

SEED = 4073


def extract_batch(task: str, split: str, batch: list[Sample], names: list[str]) -> list:
    # Each worker owns its OpenCV feature extractors.
    rows = []
    if task == "playing-cards":
        features = CardFeatures()
        for sample in batch:
            image = read_image(sample.path)
            label = names[sample.target]
            card, _, _ = features.rectify(image)
            vector = None
            if card is not None:
                vector = features.vector(card)
            rows.append((vector, label))
        return rows

    features = GestureFeatures()
    for sample in batch:
        image = read_image(sample.path)
        label = names[sample.target]
        rows.append((features.extract(image), label))
        if split == "train":
            flipped = cv2.flip(image, 1)
            rows.append((features.extract(flipped), label))
    return rows


def feature_rows(task: str, split: str, workers: int, names: list[str]) -> list:
    items = samples(task, split)
    rows = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        batch_size = ceil(len(items) / workers)
        jobs = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            jobs.append(pool.submit(extract_batch, task, split, batch, names))
        # Read jobs in submission order so training rows stay in dataset order.
        for job in jobs:
            rows.extend(job.result())
    print(f"{task} {split}: {len(rows)} feature rows", flush=True)
    return rows


def gesture_candidates(training, labels, validation):
    for cost in (1, 4, 16):
        for gamma in ("scale", 0.3, 0.5, 0.8):
            model = SVC(C=cost, gamma=gamma)
            model.fit(training, labels)
            settings = {"C": cost, "gamma": gamma}
            yield settings, {"classifier": model}, model.predict(validation)


def fit_linear_svm(training, labels, cost):
    model = LinearSVC(C=cost, dual=True, random_state=SEED, max_iter=3000)
    model.fit(training, labels)
    return model


def card_candidates(training, labels, validation):
    ranks = [label[:-1] for label in labels]
    suits = [label[-1] for label in labels]
    for cost in (0.25, 1):
        joint = fit_linear_svm(training, labels, cost)
        yield {"strategy": "joint", "C": cost}, {"classifier": joint}, joint.predict(validation)

        rank = fit_linear_svm(training, ranks, cost)
        suit = fit_linear_svm(training, suits, cost)
        predictions = np.char.add(rank.predict(validation), suit.predict(validation))
        yield {"strategy": "factorized", "C": cost}, {"rank": rank, "suit": suit}, predictions


def train(task: str, workers: int) -> None:
    names = dataset_config(task)["names"]
    rows = feature_rows(task, "train", workers, names)
    valid = feature_rows(task, "valid", workers, names)
    vocabulary = None
    candidates = card_candidates
    if task == "rock-paper-scissors":
        descriptors = np.concatenate([features.descriptors for features, _ in rows])
        rng = np.random.default_rng(SEED)
        subset = rng.choice(len(descriptors), size=min(55_000, len(descriptors)), replace=False)
        vocabulary = MiniBatchKMeans(
            n_clusters=SIFT_CLUSTERS,
            batch_size=2048,
            n_init=3,
            random_state=SEED,
        )
        vocabulary.fit(descriptors[subset])
        rows = [(gesture_vector(item, vocabulary), label) for item, label in rows]
        valid = [(gesture_vector(item, vocabulary), label) for item, label in valid]
        candidates = gesture_candidates

    features = []
    labels = []
    for vector, label in rows:
        if vector is not None:
            features.append(vector)
            labels.append(label)

    if set(labels) != set(names):
        raise ValueError("Training features must cover every class")
    located_indices = []
    validation_features = []
    expected = []
    for index, (vector, label) in enumerate(valid):
        expected.append(label)
        if vector is not None:
            located_indices.append(index)
            validation_features.append(vector)

    training = np.stack(features)
    validation = np.stack(validation_features)
    print(
        f"Usable features: train {len(features)}/{len(rows)}, valid {len(validation)}/{len(valid)}",
        flush=True,
    )
    trials = []
    best_score = -1
    for settings, model, predictions in candidates(training, labels, validation):
        # Keep localization failures in the validation denominator.
        output = [""] * len(valid)
        for index, prediction in zip(located_indices, predictions, strict=True):
            output[index] = prediction
        score = float(f1_score(expected, output, labels=names, average="macro", zero_division=0))
        trial = settings.copy()
        trial["macro_f1"] = score
        trials.append(trial)
        print(f"{settings}: macro F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_model = model
            selected = settings

    metadata = {"selected": selected, "macro_f1": best_score, "trials": trials}
    if vocabulary is not None:
        best_model["vocabulary"] = vocabulary
    else:
        metadata["localized"] = {"train": len(features), "valid": len(validation)}
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS / f"{task}-classical.joblib", compress=3)
    (MODELS / f"{task}-classical.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with threadpool_limits(limits=2):
        train(args.task, args.workers)


if __name__ == "__main__":
    main()
