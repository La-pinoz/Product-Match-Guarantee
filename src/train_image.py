"""Fine-tune a CNN so that photos of the same product get similar embeddings."""

from functools import partial
from pathlib import Path

import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data import load_listings, split_by_product
from src.models import ImageModel
from src.train import parse_arguments, train_and_test

CNN_NAME = "eca_nfnet_l0"
IMAGE_SIZE = 384
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4


class ProductPhotos(Dataset):
    def __init__(self, listings: pd.DataFrame, image_dir: Path, transform: transforms.Compose):
        self.paths = [image_dir / name for name in listings["image"]]
        self.labels, _ = pd.factorize(listings["label_group"])
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, row: int) -> tuple[dict[str, torch.Tensor], int]:
        photo = Image.open(self.paths[row]).convert("RGB")
        return {"images": self.transform(photo)}, self.labels[row]


def photo_transform(mean: tuple, std: tuple, training: bool) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5 if training else 0),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def photo_batches(
    image_dir: Path, mean: tuple, std: tuple, listings: pd.DataFrame, training: bool
) -> DataLoader:
    return DataLoader(
        ProductPhotos(listings, image_dir, photo_transform(mean, std, training)),
        batch_size=BATCH_SIZE,
        shuffle=training,
        drop_last=training,
        num_workers=4,
        pin_memory=True,
    )


def main() -> None:
    args = parse_arguments(__doc__)
    torch.manual_seed(42)
    # num_classes=0 removes the ImageNet classifier and leaves the pooled features.
    cnn = timm.create_model(CNN_NAME, pretrained=True, num_classes=0)
    image_dir = Path(args.data_dir) / "train_images"
    train_and_test(
        ImageModel(cnn),
        embedding_size=cnn.num_features,
        splits=split_by_product(load_listings(args.data_dir)),
        make_batches=partial(
            photo_batches, image_dir, cnn.pretrained_cfg["mean"], cnn.pretrained_cfg["std"]
        ),
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weights_path=args.weights_path,
    )


if __name__ == "__main__":
    main()
