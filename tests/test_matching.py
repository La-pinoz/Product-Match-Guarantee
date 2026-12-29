import numpy as np
import pandas as pd
import pytest

from src.baseline import title_neighbours
from src.evaluate import best_threshold, mean_f1, true_matches
from src.matching import blend_neighbours, select_matches


def test_mean_f1_matches_hand_calculation():
    # Listing 0 finds 1 of 2 matches: F1 = 2*1 / (2+1). Listing 1 is perfect.
    assert mean_f1([{0, 1}, {0, 1}], [{0}, {0, 1}]) == pytest.approx((2 / 3 + 1) / 2)


def test_true_matches_ignores_the_original_index():
    assert true_matches(pd.Series([7, 8, 7], index=[10, 20, 30])) == [{0, 2}, {1}, {0, 2}]


def test_select_matches_applies_threshold_and_always_includes_itself():
    similarities = np.array([[1.0, 0.9, 0.2], [0.4, 0.3, 0.1]])
    neighbours = np.array([[0, 1, 2], [0, 2, 1]])
    assert select_matches(similarities, neighbours, 0.5) == [{0, 1}, {1}]


def test_select_matches_never_exceeds_fifty():
    # Listing 0 is missing from its own neighbours, as happens with many duplicates.
    matches = select_matches(np.ones((1, 60)), np.arange(1, 61).reshape(1, -1), 0.5)
    assert len(matches[0]) == 50
    assert 0 in matches[0]


def test_nearest_listing_is_kept_below_the_threshold_only_when_asked():
    similarities = np.array([[1.0, 0.4, 0.3]])
    neighbours = np.array([[0, 2, 1]])
    assert select_matches(similarities, neighbours, 0.5) == [{0}]
    assert select_matches(similarities, neighbours, 0.5, always_keep_nearest=True) == [{0, 2}]


def test_blending_moves_a_listing_towards_its_match_only():
    embeddings = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)

    blended = blend_neighbours(embeddings, [{0, 1}, {1}, {2}])

    # Listing 0 becomes 1.0 * [1, 0] + 0.6 * [0.6, 0.8] = [1.36, 0.48], scaled to length 1.
    assert blended[0] == pytest.approx(np.array([1.36, 0.48]) / np.hypot(1.36, 0.48))
    assert blended[1:] == pytest.approx(embeddings[1:])


def test_baseline_groups_similar_titles():
    titles = pd.Series(["coklat cadbury 500gr", "cadbury coklat", "sepatu nike", "nike sepatu pria"])
    actual = true_matches(pd.Series([1, 1, 2, 2]))
    similarities, neighbours = title_neighbours(titles)
    threshold = best_threshold(actual, similarities, neighbours)
    assert mean_f1(actual, select_matches(similarities, neighbours, threshold)) == 1.0
