"""Write submission.csv for the hidden test set, using the method chosen in combine.py."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_listings
from src.embedding import embed_photos, embed_titles, join
from src.matching import blend_neighbours, select_matches
from src.search import nearest_neighbours

# Chosen on validation by combine.py: one for each blending round, then one for the final matches.
BLENDING_THRESHOLDS = (0.39, 0.57)
FINAL_THRESHOLD = 0.84


def find_matches(embeddings: np.ndarray) -> list[set[int]]:
    for threshold in BLENDING_THRESHOLDS:
        found = nearest_neighbours(embeddings)
        matches = select_matches(*found, threshold, always_keep_nearest=True)
        embeddings = blend_neighbours(embeddings, matches)
    found = nearest_neighbours(embeddings)
    return select_matches(*found, FINAL_THRESHOLD, always_keep_nearest=True)


def format_submission(posting_ids: pd.Series, matches: list[set[int]]) -> pd.DataFrame:
    ids = posting_ids.to_numpy()
    rows = [" ".join(ids[sorted(group)]) for group in matches]
    return pd.DataFrame({"posting_id": ids, "matches": rows})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="folder containing test.csv and test_images")
    parser.add_argument("text_weights")
    parser.add_argument("image_weights")
    parser.add_argument("bert_dir", help="folder holding BERT's config and tokenizer")
    parser.add_argument("output_path")
    args = parser.parse_args()

    # The batch loaders expect a product label, which the test set does not have.
    listings = load_listings(args.data_dir, "test.csv").assign(label_group=0)
    titles = embed_titles(listings, args.text_weights, args.bert_dir)
    images = embed_photos(listings, args.image_weights, Path(args.data_dir) / "test_images")
    matches = find_matches(join(images, titles))
    format_submission(listings["posting_id"], matches).to_csv(args.output_path, index=False)
    print(f"Wrote matches for {len(listings)} listings to {args.output_path}")


if __name__ == "__main__":
    main()
