"""TF-IDF title matching: the score the deep learning models have to beat."""

import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from src.data import load_listings, split_by_product
from src.evaluate import best_threshold, mean_f1, true_matches
from src.matching import MAX_MATCHES, select_matches


def title_neighbours(titles: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Cosine similarity and row number of the titles closest to each title."""
    vectors = TfidfVectorizer().fit_transform(titles)
    search = NearestNeighbors(n_neighbors=min(MAX_MATCHES, len(titles)), metric="cosine")
    distances, neighbours = search.fit(vectors).kneighbors(vectors)
    return 1 - distances, neighbours


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="folder containing train.csv")
    listings = load_listings(parser.parse_args().data_dir)
    train, validation, test = split_by_product(listings)
    print(f"Listings: {len(train)} train, {len(validation)} validation, {len(test)} test")

    # The threshold is chosen on validation, so the test score stays unbiased.
    actual = true_matches(validation["label_group"])
    threshold = best_threshold(actual, *title_neighbours(validation["title"]))

    predicted = select_matches(*title_neighbours(test["title"]), threshold)
    score = mean_f1(true_matches(test["label_group"]), predicted)
    print(f"TF-IDF baseline: test F1 {score:.4f} at threshold {threshold:.2f}")


if __name__ == "__main__":
    main()
