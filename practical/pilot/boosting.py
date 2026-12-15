"""CPU XGBoost on the same sparse inputs for all three banks."""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from threadpoolctl import ThreadpoolController

from .validation import training_rows

XGB_THREADS = 3
_thread_pools = ThreadpoolController()


def matrix(features, labels=None) -> xgb.DMatrix:
    return xgb.DMatrix(features, label=labels, nthread=XGB_THREADS)


def parameters(recipe: dict, seed: int) -> dict:
    # Fix the intercept so all clients start with identical predictions.
    return {
        "objective": "binary:logistic",
        "base_score": 0.5,
        "tree_method": "hist",
        "nthread": XGB_THREADS,
        "seed": seed,
        "eta": recipe["eta"],
        "max_depth": recipe["depth"],
        "min_child_weight": recipe["min_child_weight"],
        "lambda": recipe["l2"],
        "subsample": 0.85,
        "colsample_bytree": 0.85,
    }


def add_trees(
    train: xgb.DMatrix,
    recipe: dict,
    seed: int,
    count: int,
    previous: xgb.Booster | None = None,
) -> xgb.Booster:
    """Use the same row sampling in the search, the notebooks and the Flower clients."""
    # A lower OpenMP limit changes the sample even when nthread and the seed are fixed.
    # Restore the caller's thread limit after training.
    with _thread_pools.limit(limits=XGB_THREADS, user_api="openmp"):
        return xgb.train(parameters(recipe, seed), train, num_boost_round=count, xgb_model=previous)


def fit_booster(owner: str, recipe: dict) -> xgb.Booster:
    train = matrix(*training_rows(owner))
    return add_trees(train, recipe, recipe["seed"], count=recipe["budget"])


def probabilities(model: xgb.Booster, features) -> np.ndarray:
    return model.predict(matrix(features))
