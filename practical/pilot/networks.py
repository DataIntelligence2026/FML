"""The optimizer sees one training split. Only the central reference uses pooled rows."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from practical.bank_data import FEATURE_NAMES
from theoretical.federated_model import BinaryMLP
from .validation import training_rows


def new_network(recipe: dict, seed: int) -> BinaryMLP:
    torch.manual_seed(seed)
    return BinaryMLP(len(FEATURE_NAMES), recipe["hidden"], recipe["dropout"])


def training_tensors(owner: str) -> tuple[torch.Tensor, torch.Tensor]:
    features, labels = training_rows(owner)
    return torch.from_numpy(features.toarray()), torch.from_numpy(labels.astype(np.float32))


def learn(model: BinaryMLP, data: tuple, recipe: dict, epochs: int, seed: int):
    """Yield the model after each epoch so validation can compare training budgets."""
    features, labels = data
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=0.01)
    loss_function = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(labels), generator=shuffle)
        for indices in order.split(recipe["batch"]):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features[indices])
            loss = loss_function(logits, labels[indices])
            loss.backward()
            optimizer.step()
        yield model


@torch.inference_mode()
def probabilities(model: BinaryMLP, features) -> np.ndarray:
    model.eval()
    batches = torch.from_numpy(features.toarray()).split(4096)
    return torch.cat([model(batch).sigmoid() for batch in batches]).numpy()


def fit_network(owner: str, recipe: dict) -> BinaryMLP:
    model = new_network(recipe, recipe["seed"])
    for _ in learn(model, training_tensors(owner), recipe, recipe["budget"], recipe["seed"]):
        pass
    return model.eval()
