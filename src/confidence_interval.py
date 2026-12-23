"""Cluster bootstrap intervals for the deployed RealWaste CNN on its held-out test set."""
import paths
import csv
import json
from pathlib import Path

import numpy as np


RESULTS = paths.RESULTS


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def metrics(matrix):
    diagonal = matrix.diagonal()
    denominators = matrix.sum(axis=0) + matrix.sum(axis=1)
    return (np.divide(2 * diagonal, denominators, out=np.zeros(len(matrix)), where=denominators > 0).mean(),
            diagonal.sum() / matrix.sum())


def main():
    test = {row["path"]: row for row in read(paths.MANIFEST)
            if row["domain"] == "RealWaste" and row["split"] == "test"}
    out = RESULTS / "experiments"
    predictions = read(out / "cnn_predictions.csv")
    if len(test) != len(predictions) or {r["path"] for r in predictions} != set(test):
        raise ValueError("Predictions must cover each test image exactly once.")
    labels = sorted({row["label"] for row in test.values()})
    groups = sorted({row["group"] for row in test.values()})
    group_index = {group: index for index, group in enumerate(groups)}
    counts = np.zeros((len(groups), len(labels), len(labels)), dtype=int)
    for row in predictions:
        ref = test[row["path"]]
        if row["actual"] != ref["label"]:
            raise ValueError(f"Label mismatch: {row['path']}")
        counts[group_index[ref["group"]], labels.index(row["actual"]), labels.index(row["predicted"])] += 1
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(5000):
        group_ids = rng.integers(0, len(groups), size=len(groups))
        samples.append(metrics(counts[group_ids].sum(axis=0)))
    lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)
    result = dict(method="percentile bootstrap over pHash groups", seed=42, repetitions=len(samples),
                  images=len(test), groups=len(groups), confidence=0.95)
    for i, (key, point) in enumerate(zip(("macro_f1", "accuracy"), metrics(counts.sum(axis=0)))):
        result[key] = dict(estimate=float(point), lower=float(lower[i]), upper=float(upper[i]))
    payload = json.dumps(result, indent=2)
    (out / "confidence_interval.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
