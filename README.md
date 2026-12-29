# Shopee product matching

Finds listings of the same product from their image and title, using the data from Kaggle's
[Shopee - Price Match Guarantee](https://www.kaggle.com/competitions/shopee-product-matching).

## Results

Local scores, searching about 3,500 listings:

| Method | Test F1 |
|---|---|
| TF-IDF on titles (baseline) | 0.7836 |
| Multilingual BERT on titles | 0.8328 |
| `eca_nfnet_l0` on photos | 0.8436 |
| Both models joined | 0.9059 |
| + keep the nearest listing | 0.9136 |
| + neighbour blending, round 1 | 0.9234 |
| + neighbour blending, round 2 | **0.9256** |

**Kaggle score: 0.567 public, 0.569 private**, searching about 70,000 listings.

**Status:** the cutoffs above were chosen on a small pool of listings. `combine.py` now searches all
34,250 training listings to test whether that explains the gap.

## Run on Kaggle

The dataset and all training stay on Kaggle. Import a notebook there, attach the competition data
and turn internet on, then run all cells.

| Notebook | What it does | Accelerator |
|---|---|---|
| `01_baseline.ipynb` | TF-IDF title matching | None |
| `02_text_model.ipynb` | Fine-tunes multilingual BERT with ArcFace | GPU T4 x2 |
| `03_image_model.ipynb` | Fine-tunes `eca_nfnet_l0` with ArcFace | GPU T4 x2 |
| `04_combine.ipynb` | Joins both models and refines the matches | GPU T4 x2 |
| `05_prepare_submission.ipynb` | Packs the files the submission needs offline | None |
| `06_submission.ipynb` | Writes `submission.csv` with internet off | GPU T4 x2 |

## Evaluation

Products are split 80/10/10 into train, validation and test, and no product appears in two splits.
Thresholds are chosen on validation and scores are reported on test, using the competition's mean F1.
The number of listings searched matters: a larger pool holds more lookalikes. `combine.py` therefore
searches the validation and test listings among all 34,250. Kaggle's hidden test set has about 70,000.

## Tests

    python -m pytest
