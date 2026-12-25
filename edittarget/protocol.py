"""Paired image descriptors and deterministic leave-one-group-out inference."""

import numpy as np


def unit(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, lengths, out=np.zeros_like(x), where=lengths > 0)


def descriptors(embedding, semantic):
    """Convert aligned [pair, view, version, dim] and [pair, statistic, class] arrays."""
    n = len(embedding)
    if embedding.shape != (n, 3, 2, 768) or semantic.shape != (n, 3, 65):
        raise ValueError("expected [N,3,2,768] embeddings and [N,3,65] semantics")
    if not np.isfinite(embedding).all() or not np.isfinite(semantic).all() or (semantic < 0).any():
        raise ValueError("features must be finite and semantics nonnegative")
    delta = embedding[:, :, 1].astype(float) - embedding[:, :, 0]
    return {
        "global": unit(delta[:, 0]),
        "multi": unit(delta.mean(axis=1)),
        "semantic": unit(np.sqrt(semantic.astype(float).reshape(n, -1))),
    }


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        ids, groups, target = (archive[key] for key in ("id", "group", "target"))
        n = len(ids)
        for col in (ids, groups, target):
            if col.shape != (n,) or col.dtype.kind != "U" or (np.char.strip(col) == "").any():
                raise ValueError("id, group and target must be nonempty strings")
        if len(np.unique(ids)) != n or len(np.unique(groups)) < 2 or len(np.unique(target)) < 2:
            raise ValueError("expected unique IDs, multiple groups and multiple labels")
        features = {}
        for name, width in (("global", 768), ("multi", 768), ("semantic", 195)):
            block = archive[name].astype(float)
            if block.shape != (n, width) or not np.isfinite(block).all():
                raise ValueError(f"invalid feature matrix: {name}")
            features[name] = unit(block)
    features["fusion"] = unit(np.column_stack((features["multi"], features["semantic"])))
    return ids, groups, target, features


def folds(groups, target):
    """Each row is held out once. Every training fold must cover every class."""
    classes = np.unique(target)
    for group in np.unique(groups):
        test = groups == group
        if not np.array_equal(np.unique(target[~test]), classes):
            raise ValueError(f"holding out {group} removes a class from training")
        yield ~test, test


def predict(x, target, groups, method):
    """Cosine 1-NN or cosine class prototypes. Ties resolve by training order or label."""
    if method not in ("nn", "prototype"):
        raise ValueError("method must be nn or prototype")
    pred = np.empty_like(target)
    for train, test in folds(groups, target):
        vectors, names = x[train], target[train]
        if method == "prototype":
            labels = np.unique(names)
            vectors = unit(np.stack([vectors[names == c].mean(axis=0) for c in labels]))
            names = labels
        pred[test] = names[(x[test] @ vectors.T).argmax(axis=1)]
    return pred
