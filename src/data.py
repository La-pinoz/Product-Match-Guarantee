"""Load listings, repair their titles and split them by product."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ESCAPED_BYTES = re.compile(r"(?:\\x[0-9a-fA-F]{2})+")


def clean_title(title: str) -> str:
    """Turn escaped UTF-8 such as '\\xc3\\xa9' back into the character it stands for."""

    def decode(match: re.Match) -> str:
        return bytes.fromhex(match.group().replace("\\x", "")).decode("utf-8", errors="ignore")

    return " ".join(ESCAPED_BYTES.sub(decode, title).split())


def load_listings(data_dir: str | Path, filename: str = "train.csv") -> pd.DataFrame:
    listings = pd.read_csv(Path(data_dir) / filename)
    listings["title"] = listings["title"].map(clean_title)
    return listings


def split_by_product(listings: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, ...]:
    """Split into train, validation and test (80/10/10) with no product in two splits.

    Kaggle's hidden products are new, so ours must be new to the model too.
    """
    products = np.random.default_rng(seed).permutation(listings["label_group"].unique())
    first_cut, second_cut = int(0.8 * len(products)), int(0.9 * len(products))
    groups = products[:first_cut], products[first_cut:second_cut], products[second_cut:]
    return tuple(
        listings[listings["label_group"].isin(group)].reset_index(drop=True) for group in groups
    )
