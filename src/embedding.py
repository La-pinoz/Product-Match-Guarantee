"""Load the trained models and turn listings into embeddings."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.models import ImageModel, TextModel
from src.train import DEVICE, embed
from src.train_image import CNN_NAME, photo_batches
from src.train_text import title_batches


def load_text_model(weights_path: str, bert: str):
    """`bert` is a Hugging Face model name, or a folder holding its config and tokenizer."""
    model = TextModel(AutoModel.from_config(AutoConfig.from_pretrained(bert)))
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return model.to(DEVICE).eval(), AutoTokenizer.from_pretrained(bert)


def load_image_model(weights_path: str) -> ImageModel:
    model = ImageModel(timm.create_model(CNN_NAME, pretrained=False, num_classes=0))
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return model.to(DEVICE).eval()


def embed_titles(listings: pd.DataFrame, weights_path: str, bert: str) -> np.ndarray:
    model, tokenizer = load_text_model(weights_path, bert)
    return embed(model, title_batches(tokenizer, listings, training=False))


def embed_photos(listings: pd.DataFrame, weights_path: str, image_dir: Path) -> np.ndarray:
    model = load_image_model(weights_path)
    mean, std = model.cnn.pretrained_cfg["mean"], model.cnn.pretrained_cfg["std"]
    return embed(model, photo_batches(image_dir, mean, std, listings, training=False))


def join(images: np.ndarray, titles: np.ndarray) -> np.ndarray:
    """Dividing by sqrt(2) keeps length 1, so similarity is the average of image and title."""
    return np.hstack([images, titles]) / math.sqrt(2)
