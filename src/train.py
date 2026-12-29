"""The training loop shared by the text and image models."""

import argparse
from collections.abc import Callable
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluate import best_threshold, mean_f1, true_matches
from src.matching import select_matches
from src.models import ArcFace
from src.search import nearest_neighbours

CENTRE_LEARNING_RATE = 1e-3  # The product centres start from random, so they learn faster.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_arguments(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("data_dir", help="folder containing train.csv")
    parser.add_argument("weights_path", help="where to save the best model")
    return parser.parse_args()


def warmup_then_decay(step: int, total_steps: int) -> float:
    """Learning rate multiplier: rises to 1 over the first tenth, then falls to 0."""
    warmup_steps = total_steps // 10
    if step < warmup_steps:
        return step / warmup_steps
    return (total_steps - step) / (total_steps - warmup_steps)


def to_device(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor.to(DEVICE) for name, tensor in inputs.items()}


@torch.inference_mode()
def embed(model: nn.Module, batches: DataLoader) -> np.ndarray:
    model.eval()
    return np.concatenate([model(**to_device(inputs)).cpu().numpy() for inputs, _ in batches])


def train_one_epoch(model, arcface, batches, optimizer, schedule, scaler) -> float:
    model.train()
    total_loss = 0.0
    for inputs, labels in batches:
        loss = arcface(model(**to_device(inputs)), labels.to(DEVICE))
        optimizer.zero_grad()
        # The image model runs in 16-bit, where small gradients would round to zero unscaled.
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        total_loss += loss.item()
    return total_loss / len(batches)


def train_and_test(
    model: nn.Module,
    embedding_size: int,
    splits: tuple[pd.DataFrame, ...],
    make_batches: Callable[[pd.DataFrame, bool], DataLoader],
    epochs: int,
    learning_rate: float,
    weights_path: str,
) -> None:
    """Train with ArcFace, keep the epoch with the best validation F1 and score it on test."""
    train, validation, test = splits
    train_batches = make_batches(train, True)
    validation_batches = make_batches(validation, False)

    model.to(DEVICE)
    products = train["label_group"].nunique()
    arcface = ArcFace(embedding_size, products).to(DEVICE)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": learning_rate},
            {"params": arcface.parameters(), "lr": CENTRE_LEARNING_RATE},
        ]
    )
    total_steps = epochs * len(train_batches)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_then_decay(step, total_steps)
    )
    scaler = torch.amp.GradScaler(DEVICE)

    print(f"Training on {DEVICE}: {len(train)} listings, {products} products", flush=True)
    actual = true_matches(validation["label_group"])
    best_score, threshold = 0.0, 0.0
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        loss = train_one_epoch(model, arcface, train_batches, optimizer, schedule, scaler)
        found = nearest_neighbours(embed(model, validation_batches))
        epoch_threshold = best_threshold(actual, *found)
        score = mean_f1(actual, select_matches(*found, epoch_threshold))
        minutes = (perf_counter() - start) / 60
        print(
            f"Epoch {epoch}: loss {loss:.3f}, validation F1 {score:.4f} ({minutes:.1f} min)",
            flush=True,
        )
        if score > best_score:
            best_score, threshold = score, epoch_threshold
            torch.save(model.state_dict(), weights_path)

    # Validation chose the epoch and the threshold, so only the test score is unbiased.
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    found = nearest_neighbours(embed(model, make_batches(test, False)))
    score = mean_f1(true_matches(test["label_group"]), select_matches(*found, threshold))
    print(f"Test F1 {score:.4f} at threshold {threshold:.2f}")
