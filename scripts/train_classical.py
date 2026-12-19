"""Fit on train, then choose hyperparameters using macro F1 on valid."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from threading import local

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
from src.utils.dataset import MODELS, TASKS, dataset_config, read_image, samples

SEED = 4073


def feature_rows(task: str, split: str, workers: int, names: list[str]) -> list:
    state = local()
    is_card = task == "playing-cards"

    def process(sample):
        if not hasattr(state, "features"):
            state.features = CardFeatures() if is_card else GestureFeatures()
        features = state.features
        image = read_image(sample.path)
        label = names[sample.target]
        if is_card:
            card, _, _ = features.rectify(image)
            return [(features.vector(card) if card is not None else None, label)]
        inputs = [image]
        if split == "train":
            inputs.append(cv2.flip(image, 1))
        return [(features.extract(item), label) for item in inputs]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(process, samples(task, split)) for row in group]
    print(f"{task} {split}: {len(rows)} feature rows", flush=True)
    return rows


def gesture_candidates(training, labels, validation):
    for cost, gamma in product((1, 4, 16), ("scale", 0.3, 0.5, 0.8)):
        model = SVC(C=cost, gamma=gamma).fit(training, labels)
        yield {"C": cost, "gamma": gamma}, {"classifier": model}, model.predict(validation)


def card_candidates(training, labels, validation):
    for cost in (0.25, 1):

        def fit(targets, cost=cost):
            return LinearSVC(C=cost, dual=True, random_state=SEED, max_iter=3000).fit(
                training, targets
            )

        joint = fit(labels)
        yield {"strategy": "joint", "C": cost}, {"classifier": joint}, joint.predict(validation)

        rank = fit([label[:-1] for label in labels])
        suit = fit([label[-1] for label in labels])
        predictions = np.char.add(rank.predict(validation), suit.predict(validation))
        yield {"strategy": "factorized", "C": cost}, {"rank": rank, "suit": suit}, predictions


def train(task: str, workers: int) -> None:
    names = dataset_config(task)["names"]
    rows = feature_rows(task, "train", workers, names)
    valid = feature_rows(task, "valid", workers, names)
    vocabulary = None
    candidates = card_candidates
    if task == "rock-paper-scissors":
        descriptors = np.concatenate([item[2] for item, _ in rows])
        rng = np.random.default_rng(SEED)
        subset = rng.choice(len(descriptors), size=min(55_000, len(descriptors)), replace=False)
        vocabulary = MiniBatchKMeans(
            n_clusters=SIFT_CLUSTERS,
            batch_size=2048,
            n_init=3,
            random_state=SEED,
        ).fit(descriptors[subset])
        rows = [(gesture_vector(item, vocabulary), label) for item, label in rows]
        valid = [(gesture_vector(item, vocabulary), label) for item, label in valid]
        candidates = gesture_candidates

    features, labels = zip(
        *[(vector, label) for vector, label in rows if vector is not None], strict=True
    )
    if set(labels) != set(names):
        raise ValueError("Training features must cover every class")
    located = np.array([vector is not None for vector, _ in valid])
    validation = np.stack([vector for vector, _ in valid if vector is not None])
    expected = [label for _, label in valid]
    print(
        f"Usable features: train {len(features)}/{len(rows)}, valid {len(validation)}/{len(valid)}",
        flush=True,
    )
    trials = []
    best_score = -1
    for settings, model, predictions in candidates(np.stack(features), labels, validation):
        # Keep localization failures in the validation denominator.
        output = np.full(len(valid), "", dtype=object)
        output[located] = predictions
        score = float(
            f1_score(expected, output.tolist(), labels=names, average="macro", zero_division=0)
        )
        trials.append(settings | {"macro_f1": score})
        print(f"{settings}: macro F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score, best_model, selected = score, model, settings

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
