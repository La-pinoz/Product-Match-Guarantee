"""Fine-tune multilingual BERT so that titles of the same product get similar embeddings."""

from functools import partial

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from src.data import load_listings, split_by_product
from src.models import TextModel
from src.train import parse_arguments, train_and_test

BERT_NAME = "google-bert/bert-base-multilingual-uncased"
MAX_TOKENS = 64
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 3e-5


def tokenize(tokenizer, examples: list[tuple[str, int]]) -> tuple[dict, torch.Tensor]:
    titles, labels = zip(*examples)
    tokens = tokenizer(
        list(titles), padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
    )
    inputs = {name: tokens[name] for name in ("input_ids", "attention_mask")}
    return inputs, torch.tensor(labels)


def title_batches(tokenizer, listings: pd.DataFrame, training: bool) -> DataLoader:
    labels, _ = pd.factorize(listings["label_group"])
    return DataLoader(
        list(zip(listings["title"], labels)),
        batch_size=BATCH_SIZE if training else 256,
        shuffle=training,
        drop_last=training,
        collate_fn=partial(tokenize, tokenizer),
    )


def main() -> None:
    args = parse_arguments(__doc__)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BERT_NAME)
    model = TextModel(AutoModel.from_pretrained(BERT_NAME))
    train_and_test(
        model,
        embedding_size=model.bert.config.hidden_size,
        splits=split_by_product(load_listings(args.data_dir)),
        make_batches=partial(title_batches, tokenizer),
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weights_path=args.weights_path,
    )


if __name__ == "__main__":
    main()
