"""One XGBoost update at a bank and one aggregation at the server."""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from flwr.app import ArrayRecord
from flwr.serverapp.strategy import FedXgbBagging

from .boosting import matrix, parameters
from .validation import BANKS, training_rows


def encode(model: xgb.Booster) -> ArrayRecord:
    raw = model.save_raw(raw_format="json")
    return ArrayRecord(numpy_ndarrays=[np.frombuffer(raw, dtype=np.uint8)])


def decode(arrays: ArrayRecord) -> xgb.Booster:
    model = xgb.Booster()
    model.load_model(bytearray(arrays["0"].numpy().tobytes()))
    model.set_param({"nthread": 3})
    return model


def start_trees(recipe: dict):
    if recipe["method"] != "bagging":
        raise ValueError("Expected the bagging strategy.")
    # The first client update starts from a fixed probability of 0.5.
    return FedXgbBagging(min_train_nodes=3, min_available_nodes=3), ArrayRecord([np.empty(0, np.uint8)])


def grow_trees(bank: str, train: xgb.DMatrix, incoming: ArrayRecord, recipe: dict, step: int):
    """Continue the common booster. Only new trees go into a bagging reply."""
    raw = incoming["0"].numpy().tobytes()
    seed = recipe["seed"] + 10 * step + BANKS.index(bank)
    previous = decode(incoming) if raw else None
    prior_count = previous.num_boosted_rounds() if previous is not None else 0
    if prior_count != (step - 1) * len(BANKS):
        raise RuntimeError(f"{bank} received the wrong number of trees at step {step}.")
    updated = xgb.train(parameters(recipe, seed), train, num_boost_round=1, xgb_model=previous)
    return encode(updated[prior_count:])


def bank_update(bank: str, incoming: ArrayRecord, recipe: dict, step: int):
    from .federation import fingerprint

    train = matrix(*training_rows(bank))
    loaded = fingerprint(incoming)
    update = grow_trees(bank, train, incoming, recipe, step)
    return update, loaded, train.num_row()


def federated_booster(recipe: dict):
    from .federation import simulate

    (arrays, history), = simulate([recipe])
    model = decode(arrays)
    if model.num_boosted_rounds() != recipe["budget"] * len(BANKS):
        raise RuntimeError("The aggregated model has an unexpected tree count.")
    return model, history
