"""Join the text and image embeddings, refine the matches and measure what each step adds."""

import argparse
from pathlib import Path

import numpy as np

from src.data import load_listings, split_by_product
from src.embedding import embed_photos, embed_titles, join
from src.evaluate import best_threshold, mean_f1, true_matches
from src.matching import blend_neighbours, select_matches
from src.search import nearest_neighbours
from src.train_text import BERT_NAME


def report(
    step: str,
    embeddings: dict[str, np.ndarray],
    actual: dict[str, list[set[int]]],
    always_keep_nearest: bool = False,
) -> dict[str, list[set[int]]]:
    """Choose the threshold on validation, print both scores and return the matches."""
    found = {split: nearest_neighbours(vectors) for split, vectors in embeddings.items()}
    threshold = best_threshold(actual["validation"], *found["validation"], always_keep_nearest)
    matches = {
        split: select_matches(*neighbours, threshold, always_keep_nearest)
        for split, neighbours in found.items()
    }
    scores = [mean_f1(actual[split], matches[split]) for split in ("validation", "test")]
    print(f"{step:<24}{scores[0]:>12.4f}{scores[1]:>9.4f}{threshold:>11.2f}", flush=True)
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="folder containing train.csv and train_images")
    parser.add_argument("text_weights")
    parser.add_argument("image_weights")
    args = parser.parse_args()

    _, validation, test = split_by_product(load_listings(args.data_dir))
    splits = {"validation": validation, "test": test}
    actual = {split: true_matches(rows["label_group"]) for split, rows in splits.items()}

    image_dir = Path(args.data_dir) / "train_images"
    titles = {
        split: embed_titles(rows, args.text_weights, BERT_NAME) for split, rows in splits.items()
    }
    images = {
        split: embed_photos(rows, args.image_weights, image_dir) for split, rows in splits.items()
    }
    joined = {split: join(images[split], titles[split]) for split in splits}

    print(f"{'Step':<24}{'Validation':>12}{'Test':>9}{'Threshold':>11}")
    report("Text only", titles, actual)
    report("Image only", images, actual)
    report("Joined", joined, actual)
    matches = report("+ keep nearest", joined, actual, always_keep_nearest=True)
    for blending_round in (1, 2):
        joined = {split: blend_neighbours(joined[split], matches[split]) for split in splits}
        matches = report(f"+ blending, round {blending_round}", joined, actual, True)


if __name__ == "__main__":
    main()
