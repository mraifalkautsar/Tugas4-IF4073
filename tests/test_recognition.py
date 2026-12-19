"""Check that both recognition methods can load the distributed models."""

import json
import unittest
from contextlib import chdir
from tempfile import TemporaryDirectory

from src.recognition.classical import ClassicalRecognizer
from src.recognition.yolo import YoloRecognizer
from src.utils.dataset import ROOT, TASKS, read_image


class RecognitionTest(unittest.TestCase):
    def test_saved_models_recognize_bundled_examples(self):
        with TemporaryDirectory() as directory, chdir(directory):
            for task in TASKS:
                results = ROOT / "out" / "results" / task
                samples = json.loads((results / "metrics.json").read_text())["examples"]
                for method in ("classical", "yolo"):
                    with self.subTest(task=task, method=method):
                        path = results / "examples" / f"{method}-correct-1-input.jpg"
                        image = read_image(path)
                        if method == "classical":
                            label = ClassicalRecognizer(task).predict(image).label
                        else:
                            detections = YoloRecognizer(task).predict(image)
                            self.assertTrue(detections)
                            label = detections[0].label
                        self.assertEqual(label, samples[method]["correct-1"]["expected"])
