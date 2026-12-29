"""The networks that turn listings into embeddings, and the loss that trains them."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class TextModel(nn.Module):
    """Turns a tokenized title into one embedding by averaging BERT's word vectors."""

    def __init__(self, bert: nn.Module):
        super().__init__()
        self.bert = bert

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        words = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(words.dtype)
        return F.normalize((words * mask).sum(dim=1) / mask.sum(dim=1))


class ImageModel(nn.Module):
    """Turns a photo into one embedding using a CNN's pooled features."""

    def __init__(self, cnn: nn.Module):
        super().__init__()
        self.cnn = cnn
        self.normalize_features = nn.BatchNorm1d(cnn.num_features)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # 16-bit arithmetic makes the CNN faster and lets larger batches fit on the GPU.
        with torch.autocast("cuda", enabled=images.is_cuda):
            features = self.cnn(images)
        return F.normalize(self.normalize_features(features.float()))


class ArcFace(nn.Module):
    """Classifies the training products, but makes the correct product harder to reach.

    Each product has a learned centre. Adding a margin to the angle between a listing and its
    own centre forces listings of one product to sit closer together than plain softmax would.
    Only used in training: new products have no centre, so matching compares embeddings directly.
    """

    def __init__(self, embedding_size: int, products: int, margin: float = 0.5, scale: float = 30):
        super().__init__()
        self.centres = nn.Parameter(torch.empty(products, embedding_size))
        nn.init.xavier_uniform_(self.centres)
        self.margin = margin
        self.scale = scale

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Clamping keeps the gradient of acos finite.
        cosine = (embeddings @ F.normalize(self.centres).T).clamp(-1 + 1e-6, 1 - 1e-6)
        rows = torch.arange(len(labels), device=labels.device)
        # Past 180 degrees the cosine would rise again and reward a worse angle.
        angle = (cosine[rows, labels].acos() + self.margin).clamp(max=math.pi)
        logits = cosine.clone()
        logits[rows, labels] = angle.cos()
        return F.cross_entropy(logits * self.scale, labels)
