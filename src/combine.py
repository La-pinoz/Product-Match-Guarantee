"""Join the text and image embeddings, refine the matches and measure what each step adds."""

import argparse
import math
from functools import partial
from pathlib import Path

import numpy as np
import timm
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.data import load_listings, split_by_product
from src.evaluate import best_threshold, mean_f1, true_matches
from src.matching import blend_neighbours, select_matches
from src.models import ImageModel, TextModel
from src.search import nearest_neighbours
from src.train import DEVICE, embed
from src.train_image import CNN_NAME, photo_batches
from src.train_text import BERT_NAME, title_batches


def load_text_model(weights_path: str) -> TextModel:
    model = TextModel(AutoModel.from_config(AutoConfig.from_pretrained(BERT_NAME)))
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return model.to(DEVICE)


def load_image_model(weights_path: str) -> ImageModel:
    model = ImageModel(timm.create_model(CNN_NAME, pretrained=False, num_classes=0))
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return model.to(DEVICE)


def join(images: np.ndarray, titles: np.ndarray) -> np.ndarray:
    """Dividing by sqrt(2) keeps length 1, so similarity is the average of image and title."""
    return np.hstack([images, titles]) / math.sqrt(2)


def report(
    step: str,
    embeddings: dict[str, np.ndarray],
    actual: dict[str, list[set[int]]],
    always_keep_nearest: bool = False,
) -> dict[str, list[set[int]]]:
    """Choose the threshold on validation, print both scores and return the matches."""
    found = {split: nearest_neighbours(vectors) for split, vectors in embeddings.items()}
    threshold = best_threshold(actual["validation"], *found["validation"], always_keep_nearest)
    matches = {
        split: select_matches(*neighbours, threshold, always_keep_nearest)
        for split, neighbours in found.items()
    }
    scores = [mean_f1(actual[split], matches[split]) for split in ("validation", "test")]
    print(f"{step:<24}{scores[0]:>12.4f}{scores[1]:>9.4f}{threshold:>11.2f}", flush=True)
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="folder containing train.csv and train_images")
    parser.add_argument("text_weights")
    parser.add_argument("image_weights")
    args = parser.parse_args()

    _, validation, test = split_by_product(load_listings(args.data_dir))
    splits = {"validation": validation, "test": test}
    actual = {split: true_matches(rows["label_group"]) for split, rows in splits.items()}

    text_model = load_text_model(args.text_weights)
    image_model = load_image_model(args.image_weights)
    title_loader = partial(title_batches, AutoTokenizer.from_pretrained(BERT_NAME))
    photo_loader = partial(
        photo_batches,
        Path(args.data_dir) / "train_images",
        image_model.cnn.pretrained_cfg["mean"],
        image_model.cnn.pretrained_cfg["std"],
    )
    titles = {split: embed(text_model, title_loader(rows, False)) for split, rows in splits.items()}
    images = {
        split: embed(image_model, photo_loader(rows, False)) for split, rows in splits.items()
    }
    joined = {split: join(images[split], titles[split]) for split in splits}

    print(f"{'Step':<24}{'Validation':>12}{'Test':>9}{'Threshold':>11}")
    report("Text only", titles, actual)
    report("Image only", images, actual)
    report("Joined", joined, actual)
    matches = report("+ keep nearest", joined, actual, always_keep_nearest=True)
    for blending_round in (1, 2):
        joined = {split: blend_neighbours(joined[split], matches[split]) for split in splits}
        matches = report(f"+ blending, round {blending_round}", joined, actual, True)


if __name__ == "__main__":
    main()
