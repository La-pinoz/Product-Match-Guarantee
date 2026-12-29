import numpy as np
import pandas as pd

from src.submit import find_matches, format_submission


def test_find_matches_separates_two_products():
    embeddings = np.array([[1, 0], [0.98, 0.199], [0, 1], [0.199, 0.98]], dtype=np.float32)
    assert find_matches(embeddings) == [{0, 1}, {0, 1}, {2, 3}, {2, 3}]


def test_submission_lists_posting_ids_separated_by_spaces():
    submission = format_submission(pd.Series(["test_a", "test_b", "test_c"]), [{0, 2}, {1}, {2, 0}])
    assert submission["posting_id"].tolist() == ["test_a", "test_b", "test_c"]
    assert submission["matches"].tolist() == ["test_a test_c", "test_b", "test_a test_c"]
