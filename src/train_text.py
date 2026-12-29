"""Fine-tune multilingual BERT so that titles of the same product get similar embeddings."""

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.data import load_listings, split_by_product
from src.evaluate import best_threshold, mean_f1, true_matches
from src.matching import select_matches
from src.models import ArcFace, TextModel
from src.search import nearest_neighbours

BERT_NAME = "google-bert/bert-base-multilingual-uncased"
MAX_TOKENS = 64
BATCH_SIZE = 64
EPOCHS = 10
BERT_LEARNING_RATE = 3e-5
CENTRE_LEARNING_RATE = 1e-3  # The product centres start from random, so they learn faster.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tokenize(tokenizer, titles: list[str]) -> dict[str, torch.Tensor]:
    tokens = tokenizer(
        titles, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
    )
    return {name: tokens[name].to(DEVICE) for name in ("input_ids", "attention_mask")}


@torch.inference_mode()
def embed_titles(model: TextModel, tokenizer, titles: pd.Series) -> np.ndarray:
    model.eval()
    batches = DataLoader(titles.tolist(), batch_size=256)
    return np.concatenate([model(**tokenize(tokenizer, batch)).cpu().numpy() for batch in batches])


def train_one_epoch(model, arcface, tokenizer, batches, optimizer, schedule) -> float:
    model.train()
    total_loss = 0.0
    for titles, labels in batches:
        loss = arcface(model(**tokenize(tokenizer, titles)), labels.to(DEVICE))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        schedule.step()
        total_loss += loss.item()
    return total_loss / len(batches)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="folder containing train.csv")
    parser.add_argument("weights_path", help="where to save the best model")
    args = parser.parse_args()

    torch.manual_seed(42)
    train, validation, test = split_by_product(load_listings(args.data_dir))
    labels, products = pd.factorize(train["label_group"])
    batches = DataLoader(
        list(zip(train["title"], labels)), batch_size=BATCH_SIZE, shuffle=True, drop_last=True
    )

    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
    model = TextModel(AutoModel.from_pretrained(BERT_NAME)).to(DEVICE)
    arcface = ArcFace(model.bert.config.hidden_size, len(products)).to(DEVICE)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": BERT_LEARNING_RATE},
            {"params": arcface.parameters(), "lr": CENTRE_LEARNING_RATE},
        ]
    )
    steps = EPOCHS * len(batches)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    print(f"Training on {DEVICE}: {len(train)} titles, {len(products)} products", flush=True)
    actual = true_matches(validation["label_group"])
    best_score, threshold = 0.0, 0.0
    for epoch in range(1, EPOCHS + 1):
        loss = train_one_epoch(model, arcface, tokenizer, batches, optimizer, schedule)
        found = nearest_neighbours(embed_titles(model, tokenizer, validation["title"]))
        epoch_threshold = best_threshold(actual, *found)
        score = mean_f1(actual, select_matches(*found, epoch_threshold))
        print(f"Epoch {epoch}: loss {loss:.3f}, validation F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score, threshold = score, epoch_threshold
            torch.save(model.state_dict(), args.weights_path)

    # Validation chose the epoch and the threshold, so only the test score is unbiased.
    model.load_state_dict(torch.load(args.weights_path, map_location=DEVICE))
    found = nearest_neighbours(embed_titles(model, tokenizer, test["title"]))
    score = mean_f1(true_matches(test["label_group"]), select_matches(*found, threshold))
    print(f"Text model: test F1 {score:.4f} at threshold {threshold:.2f}")


if __name__ == "__main__":
    main()
