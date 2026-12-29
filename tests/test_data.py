import pandas as pd

from src.data import clean_title, split_by_product


def test_clean_title_decodes_escaped_utf8():
    assert clean_title(r"caf\xc3\xa9  latte") == "café latte"


def test_clean_title_keeps_normal_text_and_drops_broken_bytes():
    assert clean_title("Coklat 500gr é") == "Coklat 500gr é"
    assert clean_title(r"susu \xe2\x9d") == "susu"


def test_split_keeps_every_listing_and_never_shares_a_product():
    listings = pd.DataFrame({"label_group": [i // 3 for i in range(300)]})
    splits = split_by_product(listings)
    products = [set(split["label_group"]) for split in splits]

    assert [len(split) for split in splits] == [240, 30, 30]
    assert len(set.union(*products)) == sum(map(len, products)) == 100
