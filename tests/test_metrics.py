import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from edittarget.metrics import read_predictions, score


class MetricsTests(unittest.TestCase):
    def test_macro_recall_pools_predictions_before_averaging_classes(self):
        truth = np.array(["a", "a", "a", "b", "b"])
        pred = np.array(["a", "a", "a", "b", "a"])
        groups = np.array(["east", "east", "east", "east", "west"])

        result = score(truth, pred, groups)

        # City scores average to 1/2. Pooled class recalls are 1 and 1/2.
        self.assertAlmostEqual(result["accuracy"], 4 / 5)
        self.assertAlmostEqual(result["macro_recall"], 3 / 4)


class PredictionFileTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "predictions.csv"
        self.ids = np.array(["q2", "q1"])
        self.classes = np.array(["a", "long_label"])

    def test_reorders_rows_to_match_requested_ids(self):
        self.path.write_text("id,target\nq1,a\nq2,long_label\n", encoding="utf-8")
        pred = read_predictions(self.path, self.ids, self.classes)
        self.assertIsInstance(pred, np.ndarray)
        np.testing.assert_array_equal(pred, ["long_label", "a"])

    def test_rejects_invalid_submissions(self):
        cases = {
            "duplicate id": "id,target\nq1,a\nq2,a\nq1,a\n",
            "missing id": "id,target\nq1,a\n",
            "unknown id": "id,target\nq1,a\nq3,a\n",
            "unknown class": "id,target\nq1,a\nq2,other\n",
            "wrong header": "id,label\nq1,a\nq2,a\n",
        }
        for reason, content in cases.items():
            with self.subTest(reason=reason):
                self.path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_predictions(self.path, self.ids, self.classes)
