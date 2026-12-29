"""Nearest neighbour search over embeddings."""

import faiss
import numpy as np

from src.matching import MAX_MATCHES


def nearest_neighbours(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cosine similarity and row number of the listings closest to each listing.

    Embeddings must have length 1, which makes the inner product equal to cosine similarity.
    """
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index.search(embeddings, min(MAX_MATCHES, len(embeddings)))
