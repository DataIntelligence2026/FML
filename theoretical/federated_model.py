"""Parameter-exchanged federated model used by the simulation.

The model is intentionally small: the project compares a federated MLP against
the central gradient-boosting baseline, so the point is to make the federated
rounds real, not to squeeze out the last point of accuracy.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class BinaryMLP(nn.Module):
    """Small MLP with one logit output for binary classification."""

    def __init__(self, input_dim: int, hidden_sizes: list[int] | tuple[int, ...] = (64, 32), dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, int(size)), nn.ReLU(), nn.Dropout(dropout)])
            previous = int(size)
        layers.append(nn.Linear(previous, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def get_parameters(model: nn.Module) -> list[np.ndarray]:
    """Return independent model parameters as NumPy arrays in parameter order."""
    return [
        parameter.detach().cpu().numpy().astype(np.float32, copy=True)
        for parameter in model.parameters()
    ]


def set_parameters(model: nn.Module, parameters: list[np.ndarray]) -> None:
    """Copy NumPy parameter arrays into an existing model."""
    expected = len(list(model.parameters()))
    if len(parameters) != expected:
        raise ValueError(f"expected {expected} parameter arrays, received {len(parameters)}")
    with torch.no_grad():
        for parameter, values in zip(model.parameters(), parameters):
            parameter.copy_(torch.as_tensor(values, dtype=parameter.dtype))


def _pos_weight(labels: np.ndarray) -> torch.Tensor:
    positive = float(np.count_nonzero(labels == 1))
    negative = float(len(labels) - positive)
    if positive <= 0:
        return torch.tensor(1.0)
    return torch.tensor(negative / positive, dtype=torch.float32)


def train_local(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int = 1,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = 42,
    pos_weight: torch.Tensor | None = None,
) -> nn.Module:
    """Train one client (or the central reference) for a few local epochs."""
    torch.manual_seed(seed)
    features_t = torch.as_tensor(np.asarray(features, dtype=np.float32).copy())
    labels_t = torch.as_tensor(np.asarray(labels, dtype=np.float32).copy())
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight if pos_weight is not None else _pos_weight(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)

    model.train()
    for _ in range(max(1, int(epochs))):
        order = torch.randperm(len(features_t), generator=generator)
        for start in range(0, len(order), max(1, int(batch_size))):
            index = order[start:start + int(batch_size)]
            optimizer.zero_grad()
            loss = criterion(model(features_t[index]), labels_t[index])
            loss.backward()
            optimizer.step()
    return model


def predict_proba(model: nn.Module, features: np.ndarray, *, batch_size: int = 4096) -> np.ndarray:
    """Return positive-class probabilities for a NumPy feature matrix."""
    features_t = torch.as_tensor(np.asarray(features, dtype=np.float32).copy())
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(features_t), max(1, int(batch_size))):
            logits = model(features_t[start:start + int(batch_size)])
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.empty(0, dtype=np.float32)
