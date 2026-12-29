# Shopee product matching

Finds listings of the same product from their image and title, using the data from Kaggle's
[Shopee - Price Match Guarantee](https://www.kaggle.com/competitions/shopee-product-matching).

## Results

Test F1, with thresholds chosen on validation:

| Method | Searching 3,534 listings | Searching 34,250 listings |
|---|---|---|
| TF-IDF on titles (baseline) | 0.7836 | not measured |
| Multilingual BERT on titles | 0.8328 | 0.6854 |
| `eca_nfnet_l0` on photos | 0.8436 | 0.7357 |
| Both models joined | 0.9059 | 0.7813 |
| + keep the nearest listing | 0.9136 | 0.7976 |
| + neighbour blending, round 1 | 0.9234 | 0.8060 |
| + neighbour blending, round 2 | **0.9256** | **0.8182** |

### What the first Kaggle submission taught us

The first submission scored **0.567 public and 0.569 private**, far below the local 0.9256. Its
thresholds had been chosen while searching about 3,300 listings, but Kaggle searches about 70,000,
where many more wrong listings pass the same threshold. Searching all 34,250 listings reproduced
the problem: the same thresholds dropped to 0.7124 and returned 10.7 matches per listing. Choosing
them on the larger pool raised that to 0.8182 without retraining.

**Status:** the second submission, with stricter thresholds, is ready to run. The demo comes next.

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
