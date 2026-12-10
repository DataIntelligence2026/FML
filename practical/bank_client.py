"""One XGBoost client class, reused for every bank.

The class is adapted from ``theoretical/federated_tree.py``. The interface stays
small because the notebooks only need local training, probabilities, raw
margins and a serialisable model. Federation is a weighted average of client
margins, which is the same tree-merge idea used by the theoretical project.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_XGB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
    "tree_method": "hist",
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_jobs": 1,
}


class BankClient:
    """A local XGBoost model for exactly one bank."""

    def __init__(
        self,
        bank: str,
        X=None,
        y=None,
        params: dict | None = None,
        seed: int = 42,
        feature_names: list[str] | None = None,
    ):
        self.bank = bank
        self.X_data = X
        self.y_data = y
        self.params = {**DEFAULT_XGB_PARAMS, **(params or {})}
        self.seed = int(seed)
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.model: xgb.XGBClassifier | None = None
        self.best_iteration = None
        self._num_examples = None
        self._class_counts = None

    @property
    def num_examples(self) -> int:
        if self.y_data is not None:
            return int(len(self.y_data))
        return 0 if self._num_examples is None else int(self._num_examples)

    @property
    def class_counts(self) -> np.ndarray:
        if self.y_data is not None:
            return np.array([np.count_nonzero(self.y_data == label) for label in (0, 1)])
        if self._class_counts is None:
            return np.zeros(2, dtype=int)
        return np.asarray(self._class_counts, dtype=int)

    @property
    def num_trees(self) -> int:
        if self.model is None:
            return 0
        return int(self.model.get_booster().num_boosted_rounds())

    def _check_features(self, matrix) -> None:
        if self.feature_names is not None and matrix.shape[1] != len(self.feature_names):
            raise ValueError(
                f"{self.bank}: expected {len(self.feature_names)} features, got {matrix.shape[1]}"
            )

    def fit(self, eval_set=None, early_stopping_rounds: int | None = None, n_estimators: int | None = None):
        if self.X_data is None or self.y_data is None:
            raise ValueError(f"{self.bank}: training data is missing")
        self._check_features(self.X_data)
        params = dict(self.params)
        params["random_state"] = self.seed
        if n_estimators is not None:
            params["n_estimators"] = int(n_estimators)
        if early_stopping_rounds is not None:
            # XGBoost 2+ expects early stopping in the constructor.
            params["early_stopping_rounds"] = int(early_stopping_rounds)
        self.model = xgb.XGBClassifier(**params)
        fit_kwargs = {}
        if eval_set is not None:
            fit_kwargs["eval_set"] = eval_set
            fit_kwargs["verbose"] = False
        self.model.fit(self.X_data, self.y_data, **fit_kwargs)
        self.params = params
        self.best_iteration = getattr(self.model, "best_iteration", None)
        return self

    def _margin(self, matrix, n_trees: int | None = None) -> np.ndarray:
        if self.model is None:
            raise ValueError(f"{self.bank}: model is not fitted")
        self._check_features(matrix)
        booster = self.model.get_booster()
        kwargs = {"output_margin": True}
        if n_trees is not None:
            kwargs["iteration_range"] = (0, int(n_trees))
        return booster.predict(xgb.DMatrix(matrix), **kwargs)

    def predict_margin(self, matrix, n_trees: int | None = None) -> np.ndarray:
        return self._margin(matrix, n_trees)

    def predict_proba(self, matrix, n_trees: int | None = None) -> np.ndarray:
        if n_trees is None:
            self._check_features(matrix)
            return self.model.predict_proba(matrix)[:, 1]
        return expit(self._margin(matrix, n_trees))

    def save(self, path: str | Path) -> Path:
        if self.model is None:
            raise ValueError(f"{self.bank}: cannot save an unfitted model")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(path)
        meta = {
            "bank": self.bank,
            "seed": self.seed,
            "params": self.params,
            "feature_names": self.feature_names,
            "num_examples": self.num_examples,
            "class_counts": self.class_counts.tolist(),
            "best_iteration": None if self.best_iteration is None else int(self.best_iteration),
            "num_trees": self.num_trees,
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "BankClient":
        path = Path(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        client = cls(
            meta["bank"],
            params=meta["params"],
            seed=meta["seed"],
            feature_names=meta["feature_names"],
        )
        client.model = xgb.XGBClassifier()
        client.model.load_model(path)
        client.best_iteration = meta["best_iteration"]
        client._num_examples = meta.get("num_examples")
        client._class_counts = meta.get("class_counts")
        return client


class MergedTreeModel:
    """Weighted margin average of several independently trained client models."""

    def __init__(self, clients: list[BankClient], weights: list[float] | None = None):
        if not clients:
            raise ValueError("at least one client is required")
        self.clients = list(clients)
        self.weights = list(weights) if weights is not None else [client.num_examples for client in clients]
        if len(self.weights) != len(self.clients):
            raise ValueError("weights and clients must have the same length")
        if sum(self.weights) <= 0:
            raise ValueError("weights must sum to a positive number")

    def predict_margin(self, matrix, n_trees: int | None = None) -> np.ndarray:
        total = float(sum(self.weights))
        scores = np.zeros(matrix.shape[0], dtype=np.float64)
        for client, weight in zip(self.clients, self.weights):
            scores += (weight / total) * client.predict_margin(matrix, n_trees=n_trees)
        return scores

    def predict_proba(self, matrix, n_trees: int | None = None) -> np.ndarray:
        return expit(self.predict_margin(matrix, n_trees=n_trees))

    @property
    def max_trees(self) -> int:
        return min(client.num_trees for client in self.clients)


def metrics_from_predictions(
    probabilities: np.ndarray, y_true: np.ndarray, predicted: np.ndarray, threshold: float | None = None
) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(predicted, dtype=np.int64)

    unique = np.unique(probabilities)
    if unique.size < 2:
        roc_auc = 0.5
        pr_auc = float(y_true.mean()) if len(y_true) else 0.0
    else:
        roc_auc = float(roc_auc_score(y_true, probabilities))
        pr_auc = float(average_precision_score(y_true, probabilities))

    return {
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": float(brier_score_loss(y_true, probabilities)),
    }


def metrics_from_probs(probabilities: np.ndarray, y_true: np.ndarray, threshold: float) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predicted = (probabilities >= float(threshold)).astype(int)
    return metrics_from_predictions(probabilities, y_true, predicted, threshold=float(threshold))


def best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """Return the threshold with the best F1 on the given validation data."""
    best = (0.5, -1.0)
    for threshold in np.linspace(0.05, 0.95, 91):
        score = f1_score(y_true, (probabilities >= threshold).astype(int), zero_division=0)
        if score > best[1]:
            best = (float(threshold), float(score))
    return best


def evaluate_client(client: BankClient, X, y, threshold: float) -> dict:
    return metrics_from_probs(client.predict_proba(X), y, threshold)
