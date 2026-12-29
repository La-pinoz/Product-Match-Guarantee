# Shopee product matching

![Demo: uploading a photo and title to find matching listings](demo/demo.gif)

Finds listings of the same product from their image and title, using the data from Kaggle's
[Shopee - Price Match Guarantee](https://www.kaggle.com/competitions/shopee-product-matching).

## Results

Kaggle score, on about 70,000 hidden listings:

| Submission | Public | Private |
|---|---|---|
| First, thresholds chosen on about 3,300 listings | 0.567 | 0.569 |
| Second, stricter thresholds | 0.755 | **0.744** |

Local test F1, with thresholds chosen on validation:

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

The second submission used the same trained models with the stricter thresholds and scored **0.755
public and 0.744 private**. Its first blending threshold was raised from the measured 0.54 to 0.58,
an estimate to allow for Kaggle's larger pool.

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

## Demo

A small Streamlit app that searches a catalogue of 26 grocery listings and can answer "no confident
match". It runs on a normal CPU:

    pip install -r requirements.txt
    streamlit run app.py

The trained weights are not in this repository. Create them with notebooks 02 and 03, then put
`text_model.pt` and `image_model.pt` in `data/`, and BERT's `config.json`, `tokenizer.json` and
`tokenizer_config.json` in `data/bert/`. `demo/try_these` holds photos to upload; the two whose names
start with `not_in_catalogue` should find nothing.

The demo shows how the method works and does not measure its accuracy. It often reports another
flavour of the same brand as a match, such as Pocky Strawberry for Pocky Chocolate. It contains no
competition data: the photos come from Open Food Facts ([credits](demo/CREDITS.md)) and the titles
were written for the demo.

## Evaluation

Products are split 80/10/10 into train, validation and test, and no product appears in two splits.
Thresholds are chosen on validation and scores are reported on test, using the competition's mean F1.
The number of listings searched matters: a larger pool holds more lookalikes. `combine.py` therefore
searches the validation and test listings among all 34,250. Kaggle's hidden test set has about 70,000.

## Tests

    python -m pytest
