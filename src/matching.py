"""Turn nearest neighbours into predicted matches."""

import numpy as np

MAX_MATCHES = 50


def select_matches(
    similarities: np.ndarray, neighbours: np.ndarray, threshold: float
) -> list[set[int]]:
    """Keep neighbours above the threshold. Rows must be sorted, most similar first.

    A listing always matches itself, which counts towards Kaggle's limit of 50.
    """
    matches = []
    for listing, (scores, candidates) in enumerate(zip(similarities, neighbours)):
        others = [int(c) for c in candidates[scores >= threshold] if c != listing]
        matches.append({listing, *others[: MAX_MATCHES - 1]})
    return matches
