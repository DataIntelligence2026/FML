"""One XGBoost update at a bank and one aggregation at the server."""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from flwr.app import ArrayRecord
from flwr.serverapp.strategy import FedXgbBagging, FedXgbCyclic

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
    if recipe["method"] == "cyclic":
        return FedXgbCyclic(min_available_nodes=3), ArrayRecord([np.empty(0, np.uint8)])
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


def continue_cycle(bank: str, train: xgb.DMatrix, incoming: ArrayRecord, recipe: dict, step: int):
    """Pass the whole extended booster on to the next bank."""
    seed = recipe["seed"] + 10 * step + BANKS.index(bank)
    previous = decode(incoming) if step > 1 else None
    size = recipe["trees_per_turn"]
    if previous is not None and previous.num_boosted_rounds() != (step - 1) * size:
        raise RuntimeError(f"Incorrect tree count before {bank} at step {step}.")
    updated = xgb.train(parameters(recipe, seed), train, num_boost_round=size, xgb_model=previous)
    return encode(updated)


def bank_update(bank: str, incoming: ArrayRecord, recipe: dict, step: int):
    from .federation import fingerprint

    train = matrix(*training_rows(bank))
    loaded = fingerprint(incoming)
    if recipe["method"] == "cyclic":
        update = continue_cycle(bank, train, incoming, recipe, step)
    else:
        update = grow_trees(bank, train, incoming, recipe, step)
    return update, loaded, train.num_row()


def federated_boosters(recipes: list[dict]):
    """Share the simulation startup cost. The two models never share fitted trees."""
    from .federation import simulate

    runs = []
    for recipe, (arrays, history) in zip(recipes, simulate(recipes), strict=True):
        model = decode(arrays)
        per_step = recipe["trees_per_turn"] if recipe["method"] == "cyclic" else len(BANKS)
        if model.num_boosted_rounds() != recipe["budget"] * per_step:
            raise RuntimeError("The aggregated model has an unexpected tree count.")
        runs.append((model, history))
    return runs
