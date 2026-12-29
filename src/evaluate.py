"""Score predicted matches with the competition metric."""

import numpy as np
import pandas as pd

from src.matching import select_matches


def true_matches(label_groups: pd.Series) -> list[set[int]]:
    """For each row, the row numbers of every listing of the same product."""
    labels = label_groups.reset_index(drop=True)
    rows_by_product = {label: set(rows) for label, rows in labels.groupby(labels).groups.items()}
    return [rows_by_product[label] for label in labels]


def mean_f1(actual: list[set[int]], predicted: list[set[int]]) -> float:
    """F1 of each listing, averaged over all listings."""
    scores = [2 * len(a & p) / (len(a) + len(p)) for a, p in zip(actual, predicted, strict=True)]
    return float(np.mean(scores))


def best_threshold(
    actual: list[set[int]],
    similarities: np.ndarray,
    neighbours: np.ndarray,
    always_keep_nearest: bool = False,
) -> float:
    thresholds = np.arange(0.05, 1.0, 0.01)
    scores = [
        mean_f1(actual, select_matches(similarities, neighbours, threshold, always_keep_nearest))
        for threshold in thresholds
    ]
    return float(thresholds[np.argmax(scores)])
