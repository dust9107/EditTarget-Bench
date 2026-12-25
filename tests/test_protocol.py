import json
import unittest
from pathlib import Path

import numpy as np

from edittarget.metrics import score
from edittarget.protocol import descriptors, folds, load, predict


class ProtocolTests(unittest.TestCase):
    def test_every_group_held_out_once(self):
        ids, groups, labels, _ = load("data/open42.npz")
        self.assertEqual(len(ids), 42)
        self.assertEqual(len(np.unique(labels)), 10)
        splits = list(folds(groups, labels))
        self.assertEqual(len(splits), 5)
        held = np.zeros(len(ids), dtype=int)
        for train, test in splits:
            self.assertFalse(set(groups[train]) & set(groups[test]))
            self.assertFalse((train & test).any())
            held += test
        np.testing.assert_array_equal(held, np.ones(42, dtype=int))

    def test_missing_training_class_rejected(self):
        with self.assertRaisesRegex(ValueError, "removes a class"):
            list(folds(np.array(["north", "south"]), np.array(["a", "b"])))

    def test_query_labels_unavailable_to_classifier(self):
        _, groups, y, features = load("data/open42.npz")
        test = groups == "Commercial"
        changed = y.copy()
        changed[test] = np.roll(y[test], 1)
        self.assertTrue((changed != y).any())
        for model in ("nn", "prototype"):
            x = features["fusion"]
            np.testing.assert_array_equal(
                predict(x, y, groups, model)[test], predict(x, changed, groups, model)[test]
            )

    def test_descriptors_preserve_edit_direction_and_zero_rows(self):
        emb = np.zeros((2, 3, 2, 768))
        emb[0, 0, 1, 1] = 1
        sem = np.zeros((2, 3, 65))
        x = descriptors(emb, sem)
        inverse = descriptors(emb[:, :, ::-1], sem)
        self.assertEqual(x["multi"][0, 1], 1)
        self.assertEqual(x["multi"][1].sum(), 0)
        np.testing.assert_array_equal(x["global"], -inverse["global"])

    def test_open42_results_match_snapshot(self):
        _, groups, y, features = load("data/open42.npz")
        expected = json.loads(Path("results/open42.json").read_text(encoding="utf-8"))
        self.assertEqual(len(expected), 8)
        for method in ("nn", "prototype"):
            for name, x in features.items():
                with self.subTest(method=method, features=name):
                    result = score(y, predict(x, y, groups, method), groups)
                    self.assertEqual(result, expected[f"{method}-{name}"])
