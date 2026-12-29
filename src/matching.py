"""Turn nearest neighbours into predicted matches."""

import numpy as np

MAX_MATCHES = 50


def select_matches(
    similarities: np.ndarray,
    neighbours: np.ndarray,
    threshold: float,
    always_keep_nearest: bool = False,
) -> list[set[int]]:
    """Keep neighbours above the threshold. Rows must be sorted, most similar first.

    A listing always matches itself, which counts towards Kaggle's limit of 50.
    Every product in the competition has at least two listings, so there it also makes sense
    to keep the nearest other listing even when it is below the threshold.
    """
    matches = []
    for listing, (scores, candidates) in enumerate(zip(similarities, neighbours)):
        is_other = candidates != listing
        scores, others = scores[is_other], candidates[is_other]
        keep = int((scores >= threshold).sum())
        if always_keep_nearest:
            keep = max(keep, 1)
        matches.append({listing, *others[: min(keep, MAX_MATCHES - 1)].tolist()})
    return matches


def blend_neighbours(embeddings: np.ndarray, matches: list[set[int]]) -> np.ndarray:
    """Replace each embedding with the average of its matches, weighted by similarity.

    This pulls a listing towards its group, so an unusual photo or title can still be found
    through the listings it resembles.
    """
    blended = np.empty_like(embeddings)
    for listing, group in enumerate(matches):
        members = embeddings[list(group)]
        weights = members @ embeddings[listing]
        blended[listing] = weights @ members
    return blended / np.linalg.norm(blended, axis=1, keepdims=True)
