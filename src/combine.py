"""Join the text and image embeddings, refine the matches and measure what each step adds.

Every listing is searched against all 34,250, not only its own split. A bigger pool contains
more lookalikes, so cutoffs chosen on a small pool are too loose for Kaggle's 70,000 listings.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_listings, split_by_product
from src.embedding import embed_photos, embed_titles, join
from src.evaluate import best_threshold, mean_f1, true_matches
from src.matching import blend_neighbours, select_matches
from src.search import nearest_neighbours
from src.submit import find_matches
from src.train_text import BERT_NAME


class Report:
    """Prints the scores of each step for the validation and test rows of the pool."""

    def __init__(self, actual: list[set[int]], validation: slice, test: slice):
        self.actual = actual
        self.validation = validation
        self.test = test
        true_size = np.mean([len(group) for group in actual[test]])
        print(f"Listings per test product, averaged over listings: {true_size:.1f}")
        print(f"{'Step':<26}{'Validation':>11}{'Test':>8}{'Matches':>9}{'Threshold':>11}")

    def show(self, step: str, matches: list[set[int]], threshold: float | None = None) -> None:
        validation, test = (
            mean_f1(self.actual[rows], matches[rows]) for rows in (self.validation, self.test)
        )
        size = np.mean([len(group) for group in matches[self.test]])
        cutoff = "" if threshold is None else f"{threshold:.2f}"
        print(f"{step:<26}{validation:>11.4f}{test:>8.4f}{size:>9.1f}{cutoff:>11}", flush=True)

    def tune(
        self, step: str, embeddings: np.ndarray, always_keep_nearest: bool = False
    ) -> list[set[int]]:
        """Choose the threshold on validation, show the scores and return everyone's matches."""
        similarities, neighbours = nearest_neighbours(embeddings)
        rows = self.validation
        threshold = best_threshold(
            self.actual[rows], similarities[rows], neighbours[rows], always_keep_nearest
        )
        matches = select_matches(similarities, neighbours, threshold, always_keep_nearest)
        self.show(step, matches, threshold)
        return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="folder containing train.csv and train_images")
    parser.add_argument("text_weights")
    parser.add_argument("image_weights")
    args = parser.parse_args()

    train, validation, test = split_by_product(load_listings(args.data_dir))
    # Validation comes first so that its row numbers are the same in the pool.
    pool = pd.concat([validation, test, train], ignore_index=True)
    titles = embed_titles(pool, args.text_weights, BERT_NAME)
    images = embed_photos(pool, args.image_weights, Path(args.data_dir) / "train_images")
    joined = join(images, titles)

    report = Report(
        true_matches(pool["label_group"]),
        validation=slice(0, len(validation)),
        test=slice(len(validation), len(validation) + len(test)),
    )
    report.show("Cutoffs now in submit.py", find_matches(joined))
    report.tune("Text only", titles)
    report.tune("Image only", images)
    report.tune("Joined", joined)
    matches = report.tune("+ keep nearest", joined, always_keep_nearest=True)
    for blending_round in (1, 2):
        joined = blend_neighbours(joined, matches)
        matches = report.tune(f"+ blending, round {blending_round}", joined, True)


if __name__ == "__main__":
    main()
