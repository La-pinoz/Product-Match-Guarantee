# Shopee product matching

Finds listings of the same product from their image and title, using the data from Kaggle's
[Shopee - Price Match Guarantee](https://www.kaggle.com/competitions/shopee-product-matching).

## Results

| Method | Test F1 |
|---|---|
| TF-IDF on titles (baseline) | 0.7836 |
| Multilingual BERT on titles | 0.8328 |

**Status:** the image model is ready to train. Combining both models comes next.

## Run on Kaggle

The dataset and all training stay on Kaggle. Import a notebook there, attach the competition data
and turn internet on, then run all cells.

| Notebook | What it does | Accelerator |
|---|---|---|
| `01_baseline.ipynb` | TF-IDF title matching | None |
| `02_text_model.ipynb` | Fine-tunes multilingual BERT with ArcFace | GPU T4 x2 |
| `03_image_model.ipynb` | Fine-tunes `eca_nfnet_l0` with ArcFace | GPU T4 x2 |

## Evaluation

Products are split 80/10/10 into train, validation and test, and no product appears in two splits.
Thresholds are chosen on validation and scores are reported on test, using the competition's mean F1.
These splits are far smaller than Kaggle's hidden test set (about 70,000 listings), so matching is
easier and local scores will be higher than leaderboard scores.

## Tests

    python -m pytest
