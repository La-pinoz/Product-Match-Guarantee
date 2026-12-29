"""Demo: upload a product photo and title to find listings of the same product."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from src.data import clean_title
from src.embedding import load_image_model, load_text_model
from src.train_image import photo_transform
from src.train_text import tokenize

DEMO_DIR = Path("demo")
WEIGHTS_DIR = Path("data")
# The threshold combine.py chose for the joined models when searching 34,250 listings. The demo
# skips "keep the nearest listing", so that it can say when a product is not in the catalogue.
THRESHOLD = 0.52
COLUMNS = 5


@st.cache_resource(show_spinner="Loading the models...")
def load_models():
    text_model, tokenizer = load_text_model(WEIGHTS_DIR / "text_model.pt", WEIGHTS_DIR / "bert")
    return text_model, tokenizer, load_image_model(WEIGHTS_DIR / "image_model.pt")


@torch.inference_mode()
def embed(photos: list[Image.Image], titles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    text_model, tokenizer, image_model = load_models()
    device = next(text_model.parameters()).device
    config = image_model.cnn.pretrained_cfg
    transform = photo_transform(config["mean"], config["std"], training=False)
    images = torch.stack([transform(photo.convert("RGB")) for photo in photos])
    tokens, _ = tokenize(tokenizer, [(clean_title(title), 0) for title in titles])
    tokens = {name: tensor.to(device) for name, tensor in tokens.items()}
    return image_model(images.to(device)).cpu().numpy(), text_model(**tokens).cpu().numpy()


@st.cache_data(show_spinner="Reading the catalogue...")
def load_catalogue() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    catalogue = pd.read_csv(DEMO_DIR / "catalogue.csv")
    photos = [Image.open(DEMO_DIR / "photos" / name) for name in catalogue["image"]]
    return catalogue, *embed(photos, list(catalogue["title"]))


def search(photo: Image.Image, title: str) -> pd.DataFrame:
    """Score every catalogue listing against the upload, best first."""
    catalogue, catalogue_images, catalogue_titles = load_catalogue()
    image, words = embed([photo], [title])
    results = catalogue.assign(
        photo_score=catalogue_images @ image[0], title_score=catalogue_titles @ words[0]
    )
    # The average is the similarity of the joined embeddings.
    results["score"] = (results["photo_score"] + results["title_score"]) / 2
    return results.sort_values("score", ascending=False)


def show(results: pd.DataFrame) -> None:
    matches = int((results["score"] >= THRESHOLD).sum())
    if matches:
        st.success(f"Found {matches} matching listing{'s' if matches > 1 else ''}")
    else:
        st.warning("No confident match. These are the closest listings.")
    columns = st.columns(COLUMNS)
    for place, result in enumerate(results.head(max(matches, COLUMNS)).itertuples()):
        with columns[place % COLUMNS]:
            photo = Image.open(DEMO_DIR / "photos" / result.image)
            st.image(ImageOps.pad(photo.convert("RGB"), (300, 300), color="white"))
            st.markdown("**✅ Match**" if result.score >= THRESHOLD else "Not a match")
            st.write(result.title)
            st.caption(
                f"Combined {result.score:.2f}  \n"
                f"Photo {result.photo_score:.2f}  \nTitle {result.title_score:.2f}"
            )


st.set_page_config(page_title="Product matching", layout="wide")
st.title("Find listings of the same product")
catalogue, _, _ = load_catalogue()
st.write(f"Upload a photo and type a title to search {len(catalogue)} demo listings.")

left, right = st.columns([1, 3])
with left:
    upload = st.file_uploader("Product photo", type=["jpg", "jpeg", "png"])
    title = st.text_input("Listing title", placeholder="Pocky coklat 1 box")
    if upload:
        st.image(upload)
with right:
    if upload and title.strip():
        show(search(Image.open(upload), title))
    else:
        st.info("Add both a photo and a title to search.")
