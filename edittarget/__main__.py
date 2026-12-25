"""Run all baselines or score out-of-fold predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .metrics import read_predictions, score
from .protocol import load, predict


def main():
    parser = argparse.ArgumentParser(prog="python -m edittarget", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/open42.npz"))
    parser.add_argument("--report", type=Path, help="write aggregate metrics as JSON")
    commands = parser.add_subparsers(required=True, dest="action")
    run = commands.add_parser("run", help="evaluate four feature sets with two classifiers")
    run.add_argument("--predictions", type=Path, help="directory for out-of-fold prediction CSVs")
    check = commands.add_parser("score", help="evaluate one id,target CSV")
    check.add_argument("path", type=Path)
    args = parser.parse_args()
    ids, groups, target, features = load(args.data)
    metrics = {}
    if args.action == "score":
        pred = read_predictions(args.path, ids, np.unique(target))
        metrics["submission"] = score(target, pred, groups)
    else:
        if args.predictions:
            args.predictions.mkdir(parents=True, exist_ok=True)
        for model in ("nn", "prototype"):
            for view, x in features.items():
                key = f"{model}-{view}"
                pred = predict(x, target, groups, model)
                metrics[key] = score(target, pred, groups)
                if args.predictions:
                    with (args.predictions / f"{key}.csv").open("w", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow(["id", "target"])
                        writer.writerows(zip(ids, pred, strict=True))

    print(f"{len(ids)} pairs | {len(np.unique(groups))} held-out groups | {len(np.unique(target))} classes")
    print(f"{'Method':22s} {'Macro recall':>13s} {'Accuracy':>11s}")
    for name, row in metrics.items():
        print(f"{name:22s} {row['macro_recall']:13.2%} {row['accuracy']:11.2%}")
    if args.report:
        args.report.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
