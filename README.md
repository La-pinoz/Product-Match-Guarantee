# Shopee product matching

Finds listings of the same product from their image and title, using the data from Kaggle's
[Shopee - Price Match Guarantee](https://www.kaggle.com/competitions/shopee-product-matching).

**Status:** the TF-IDF baseline is ready to run. The image and text models come next.

## Run on Kaggle

The dataset and all training stay on Kaggle. Import `notebooks/01_baseline.ipynb` there, attach
the competition data, turn internet on, set the repo URL and run all cells.

## Evaluation

Products are split 80/10/10 into train, validation and test, and no product appears in two splits.
Thresholds are chosen on validation and scores are reported on test, using the competition's mean F1.
These splits are far smaller than Kaggle's hidden test set (about 70,000 listings), so matching is
easier and local scores will be higher than leaderboard scores.

## Tests

    python -m pytest
