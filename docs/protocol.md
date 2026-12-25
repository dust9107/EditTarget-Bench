# Evaluation protocol

## Question

Given paired descriptors from an original and an edited image, which object class was targeted? A change outside the intended region can be visually stronger than the target. We test whether semantic evidence improves upon differences between visual embeddings.

## Partitions

| Track | Grouping | Held-out counts | Class support | Access |
|---|---|---|---|---|
| Open42 | Scene type | Commercial 12, Industrial 8, Mixed use 17, Public/open space 3, Residential 2 | 2–8 per class | Descriptors, labels, scorer and reports |
| City100 | City | Abuja 14, Amsterdam 27, San Francisco 7, Santiago 15, Singapore 37 | 10 per class | Aggregate reports only |

Each fold withholds one entire group, fits on the other four, and predicts once for each withheld row. There are five folds per track. Open42 is a subset of City100. They use different grouping rules and training sizes. Comparing their percentages does not isolate a city effect. Historical development scores on a single 42/58 split are excluded from these results.

## Descriptors and models

The input blocks are defined on the [data card](../data/README.md). Each row is normalized independently before fitting. The fusion vector concatenates the unit multi-view and semantic blocks and normalizes again. For nonzero inputs, cosine similarity of two fused vectors is the mean of their two block similarities.

- **1-NN** selects the training row with the largest cosine similarity. Ties use the first training row in archive order.
- **Prototype** averages normalized training rows within each class and L2-normalizes the class means. A query takes the class with the largest dot product. Ties use lexical label order.

Both classifiers run on global visual change, multi-view visual change, semantics alone and equal-weight fusion. Each fold uses training labels only. No learned encoders, network calls, sampling or per-fold threshold selection are involved.

## Scoring

The primary score is macro recall. Concatenate all held-out predictions, compute correct / total for each true class, then average across classes. Accuracy weights every row equally. The two scores coincide in City100 because each class has ten examples. Per-group accuracy is descriptive. We do not average fold-level recall because some groups omit entire classes.

For an external model, write exactly one row per ID in an `id,target` CSV. Row order is irrelevant. The scorer rejects invalid headers, missing, duplicate or unknown IDs and unknown labels. A score verifies alignment and correctness, not whether an external method respected the split. This is an open evaluation, not a sealed leaderboard.

```python
import csv
from pathlib import Path
import numpy as np
from edittarget.protocol import folds, load

ids, groups, y, x = load(Path("data/open42.npz"))
out = np.empty_like(y)
for train, test in folds(groups, y):
    # Replace this training-only majority baseline with your model.
    labels, counts = np.unique(y[train], return_counts=True)
    out[test] = labels[counts.argmax()]
with open("majority.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "target"])
    writer.writerows(zip(ids, out, strict=True))
```

Run `python -m edittarget score majority.csv` from the repository root.

## Interpretation

City100 reuses previously studied data. No fold shares a city between training and evaluation, but the benchmark design benefited from prior work on the same examples. It measures cross-validation on this collection. It does not establish how well a model performs on new independent images. With only five groups and some very small folds, avoid claims of statistical significance. Open42 is intentionally small and public. Neither track measures the performance of an autonomous coding agent.
