"""Scoring and prediction-file validation for a single out-of-fold run."""

import csv

import numpy as np


def read_predictions(path, ids, classes):
    """Accept an exact permutation of the expected IDs, with one label per ID."""
    allowed = set(classes)
    expected = set(ids)
    found = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["id", "target"]:
            raise ValueError("expected CSV header id,target")
        for row in reader:
            if len(row) != 2:
                raise ValueError(f"line {reader.line_num}: expected exactly two fields")
            key, label = row
            if key not in expected or key in found:
                raise ValueError(f"unexpected or duplicate ID: {key!r}")
            if label not in allowed:
                raise ValueError(f"unknown target: {label!r}")
            found[key] = label
    if len(found) != len(expected):
        raise ValueError(f"missing {len(expected) - len(found)} predictions")
    return np.array([found[key] for key in ids])


def score(truth, pred, groups):
    """Pool out-of-fold predictions, then give each target equal weight."""
    if truth.ndim != 1 or truth.shape != pred.shape or groups.shape != truth.shape or not len(truth):
        raise ValueError("expected equally sized nonempty vectors")
    labels, ref = np.unique(truth, return_inverse=True)
    if not np.isin(pred, labels).all():
        raise ValueError("unknown predicted class")
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    np.add.at(matrix, (ref, np.searchsorted(labels, pred)), 1)
    recall = matrix.diagonal() / matrix.sum(axis=1)
    hits = truth == pred
    slices = {}
    for group in np.unique(groups):
        part = hits[groups == group]
        slices[str(group)] = {"correct": int(part.sum()), "n": len(part)}
    return {
        "macro_recall": float(recall.mean()),
        "accuracy": float(hits.mean()),
        "groups": slices,
        "labels": labels.tolist(),
        "recall": recall.tolist(),
        "confusion": matrix.tolist(),
    }
