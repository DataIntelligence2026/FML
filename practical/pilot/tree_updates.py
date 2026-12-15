"""One XGBoost update at a bank and one aggregation at the server."""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from flwr.app import ArrayRecord
from flwr.serverapp.strategy import FedXgbBagging, FedXgbCyclic

from .boosting import XGB_THREADS, add_trees
from .validation import BANKS


def encode(model: xgb.Booster) -> ArrayRecord:
    raw = model.save_raw(raw_format="json")
    return ArrayRecord(numpy_ndarrays=[np.frombuffer(raw, dtype=np.uint8)])


def decode(arrays: ArrayRecord) -> xgb.Booster:
    model = xgb.Booster()
    model.load_model(bytearray(arrays["0"].numpy().tobytes()))
    model.set_param({"nthread": XGB_THREADS})
    return model


def start_trees(recipe: dict):
    empty_model = ArrayRecord([np.empty(0, np.uint8)])
    if recipe["method"] == "cyclic":
        strategy = FedXgbCyclic(min_available_nodes=len(BANKS))
    elif recipe["method"] == "bagging":
        strategy = FedXgbBagging(min_train_nodes=len(BANKS), min_available_nodes=len(BANKS))
    else:
        raise ValueError(f"Unknown strategy: {recipe['method']}")
    return strategy, empty_model


def previous_model(incoming: ArrayRecord, expected_trees: int) -> xgb.Booster | None:
    """Both strategies start empty and then continue the model from the server."""
    model = decode(incoming) if incoming["0"].numpy().size else None
    actual = model.num_boosted_rounds() if model is not None else 0
    if actual != expected_trees:
        raise RuntimeError(f"Expected {expected_trees} trees from the server, received {actual}.")
    return model


def grow_trees(bank: str, train: xgb.DMatrix, incoming: ArrayRecord, recipe: dict, step: int):
    """Continue the common booster. Only new trees go into a bagging reply."""
    prior_count = (step - 1) * len(BANKS)
    previous = previous_model(incoming, prior_count)
    seed = recipe["seed"] + 10 * step + BANKS.index(bank)
    updated = add_trees(train, recipe, seed, count=1, previous=previous)
    return encode(updated[prior_count:])


def continue_cycle(bank: str, train: xgb.DMatrix, incoming: ArrayRecord, recipe: dict, step: int):
    """Pass the whole extended booster on to the next bank."""
    size = recipe["trees_per_turn"]
    previous = previous_model(incoming, (step - 1) * size)
    seed = recipe["seed"] + 10 * step + BANKS.index(bank)
    updated = add_trees(train, recipe, seed, count=size, previous=previous)
    return encode(updated)
