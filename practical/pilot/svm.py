"""Train a linear support vector machine on one bank or on the central reference."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.linear_model import SGDClassifier

from practical.bank_data import FEATURE_NAMES, SCALE
from .validation import training_rows

# Each pair gives the width of a band and the start of the final, open-ended band.
# The order matches the five numeric inputs from notebook 02.
BANDS = (
    (5, 100),       # Age in years
    (1, 16),        # Education level
    (50, 20_000),   # Capital gain in USD
    (50, 5_000),    # Capital loss in USD
    (5, 100),       # Hours per week
)


def design_matrix(features, use_bands: bool) -> sparse.csr_matrix:
    """Keep the original inputs. Optionally add one active column per numeric input."""
    features = features.astype(np.float64, copy=False)
    if not use_bands:
        return features

    # Recover the original units before assigning bands. Only five columns are dense.
    values = features[:, :5].toarray() * SCALE
    values[:, 2:4] = np.expm1(values[:, 2:4])
    values = np.rint(values).astype(int)

    rows = np.arange(len(values))
    blocks = [features]
    for column, (width, limit) in enumerate(BANDS):
        band = np.clip(values[:, column], 0, limit) // width
        shape = (len(rows), limit // width + 1)
        indicators = sparse.csr_matrix((np.ones(len(rows)), (rows, band)), shape=shape)
        blocks.append(indicators)
    return sparse.hstack(blocks, format="csr")


@dataclass
class LinearSVM:
    weights: np.ndarray
    intercept: np.ndarray
    use_bands: bool

    def margin(self, matrix) -> np.ndarray:
        """A larger score gives more evidence for the higher income class."""
        return matrix @ self.weights + self.intercept[0]

    def save(self, path: Path) -> None:
        np.savez(path, weights=self.weights, intercept=self.intercept, use_bands=self.use_bands)

    @classmethod
    def load(cls, path: Path) -> LinearSVM:
        with np.load(path) as saved:
            return cls(saved["weights"], saved["intercept"], bool(saved["use_bands"]))


def initial_model(use_bands: bool) -> LinearSVM:
    size = len(FEATURE_NAMES)
    if use_bands:
        size += sum(limit // width + 1 for width, limit in BANDS)
    return LinearSVM(np.zeros(size), np.zeros(1), use_bands)


def train_svm(matrix, labels, start: LinearSVM, recipe: dict, epochs: int, seed: int) -> LinearSVM:
    """Start from the supplied model. Average the SGD steps within this fit."""
    classifier = SGDClassifier(
        loss=recipe["loss"],
        penalty="l2",
        alpha=recipe["alpha"],
        learning_rate="constant",
        eta0=recipe["learning_rate"],
        average=True,
        max_iter=epochs,
        tol=None,
        random_state=seed,
    )
    classifier.fit(
        matrix,
        labels,
        coef_init=start.weights.copy().reshape(1, -1),
        intercept_init=start.intercept.copy(),
    )
    return LinearSVM(classifier.coef_[0], classifier.intercept_, start.use_bands)


def fit_svm(owner: str, recipe: dict) -> LinearSVM:
    features, labels = training_rows(owner)
    start = initial_model(recipe["use_bands"])
    matrix = design_matrix(features, start.use_bands)
    return train_svm(matrix, labels, start, recipe, epochs=recipe["budget"], seed=recipe["seed"])


def decision_scores(model: LinearSVM, features) -> np.ndarray:
    return model.margin(design_matrix(features, model.use_bands))
