import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models import ArcFace, TextModel
from src.search import nearest_neighbours


def test_text_model_ignores_padding():
    words = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [9.0, -9.0]]])
    model = TextModel(torch.nn.Identity())
    model.bert.forward = lambda **_: SimpleNamespace(last_hidden_state=words)

    embedding = model(torch.zeros(1, 3, dtype=torch.long), torch.tensor([[1, 1, 0]]))

    assert embedding[0].tolist() == pytest.approx([math.sqrt(0.5)] * 2)


def test_arcface_adds_the_margin_to_the_correct_product_only():
    arcface = ArcFace(embedding_size=2, products=2, margin=0.5, scale=30)
    arcface.centres.data = torch.eye(2)
    angle = 0.3  # From centre 0, so the angle to centre 1 is 90 degrees minus this.
    embedding = torch.tensor([[math.cos(angle), math.sin(angle)]])

    expected = F.cross_entropy(
        30 * torch.tensor([[math.cos(angle + 0.5), math.sin(angle)]]), torch.tensor([0])
    )

    assert arcface(embedding, torch.tensor([0])).item() == pytest.approx(expected.item(), abs=1e-4)


def test_arcface_gradient_is_finite_when_embedding_equals_centre():
    arcface = ArcFace(embedding_size=2, products=2)
    arcface.centres.data = torch.eye(2)
    embedding = torch.tensor([[1.0, 0.0]], requires_grad=True)
    arcface(embedding, torch.tensor([0])).backward()
    assert embedding.grad.isfinite().all()


def test_nearest_neighbours_returns_cosine_similarity_most_similar_first():
    embeddings = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    similarities, neighbours = nearest_neighbours(embeddings)
    assert neighbours[0].tolist() == [0, 1, 2]
    assert similarities[0].tolist() == pytest.approx([1, 0.6, 0])
