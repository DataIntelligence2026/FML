"""CPU XGBoost on the same sparse inputs for all three banks."""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from .validation import training_rows


def matrix(features, labels=None) -> xgb.DMatrix:
    return xgb.DMatrix(features, label=labels, nthread=3)


def parameters(recipe: dict, seed: int) -> dict:
    # Fix the intercept so all clients start with identical predictions.
    return {
        "objective": "binary:logistic", "base_score": 0.5,
        "tree_method": "hist", "nthread": 3, "seed": seed,
        "eta": recipe["eta"], "max_depth": recipe["depth"],
        "min_child_weight": recipe["min_child_weight"], "lambda": recipe["l2"],
        "subsample": 0.85, "colsample_bytree": 0.85,
    }


def fit_booster(owner: str, recipe: dict) -> xgb.Booster:
    train = matrix(*training_rows(owner))
    return xgb.train(parameters(recipe, recipe["seed"]), train, num_boost_round=recipe["budget"])


def probabilities(model: xgb.Booster, features) -> np.ndarray:
    return model.predict(matrix(features))
