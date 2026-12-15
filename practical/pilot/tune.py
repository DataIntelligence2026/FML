"""Run from the FML root with python -m practical.pilot.tune STAGE."""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from .validation import BANKS, SEEDS, read_split, record_selection, validation_curve

CENTRAL_NETS = [
    dict(hidden=[64, 32], dropout=0.15, lr=0.003, batch=2048),
    dict(hidden=[128, 64], dropout=0.20, lr=0.002, batch=2048),
    dict(hidden=[96, 48], dropout=0.08, lr=0.0015, batch=1024),
]


def tune_network(owner: str, candidates: list[dict]) -> None:
    import torch
    from .networks import learn, new_network, probabilities, training_tensors

    torch.set_num_threads(1)
    data = training_tensors(owner)
    banks = BANKS if owner == "central" else (owner,)
    validation = [read_split(bank, "validation") for bank in banks]
    trials = defaultdict(dict)

    def test_budgets(index: int, budgets: tuple[int, ...]) -> None:
        recipe = candidates[index]
        for seed in SEEDS:
            model = new_network(recipe, seed)
            for epoch, model in enumerate(learn(model, data, recipe, max(budgets), seed), 1):
                if epoch in budgets:
                    curves = [validation_curve(labels, probabilities(model, features))
                              for features, labels in validation]
                    trials[index, epoch][seed] = np.mean(curves, axis=0)
            print(owner, index, seed, "done", flush=True)

    for index in range(len(candidates)):
        test_budgets(index, (4, 8, 12, 16))

    # If the winner hits the limit, check whether two longer runs help.
    best_index, epochs = max(trials, key=lambda key: np.mean(list(trials[key].values()), axis=0).max())
    if epochs == 16:
        test_budgets(best_index, (24, 32))
    record_selection("nn_" + owner.replace(" ", ""), trials, candidates)


LOCAL_NETS = [
    dict(hidden=[32, 16], dropout=0.10, lr=0.003, batch=1024),
    dict(hidden=[48, 24], dropout=0.15, lr=0.002, batch=1024),
    dict(hidden=[48, 16], dropout=0.05, lr=0.002, batch=512),
]


FEDERATED_NETS = [
    dict(hidden=[64, 32], dropout=0.10, lr=0.002, batch=1024, local_epochs=2),
    dict(hidden=[96, 48], dropout=0.15, lr=0.0015, batch=1024, local_epochs=3),
]


def tune_federated_network() -> None:
    import torch
    from theoretical.federated_model import set_parameters
    from .federation import simulate
    from .networks import new_network, probabilities

    torch.set_num_threads(1)
    validation = [read_split(bank, "validation") for bank in BANKS]
    trials = defaultdict(dict)

    def evaluate(recipe, step, arrays):
        if step in (3, 5, 8, 10):
            model = new_network(recipe, recipe["seed"])
            set_parameters(model, arrays.to_numpy_ndarrays())
            curves = [validation_curve(labels, probabilities(model, features))
                      for features, labels in validation]
            trials[recipe["candidate"], step][recipe["seed"]] = np.mean(curves, axis=0)

    jobs = [dict(recipe, seed=seed, candidate=index, budget=10)
            for index, recipe in enumerate(FEDERATED_NETS) for seed in SEEDS]
    simulate(jobs, evaluate)
    record_selection("nn_federated", trials, FEDERATED_NETS)


TREE_CANDIDATES = [
    dict(depth=4, eta=0.12, min_child_weight=5, l2=2),
    dict(depth=6, eta=0.09, min_child_weight=10, l2=4),
    dict(depth=8, eta=0.06, min_child_weight=15, l2=6),
]


def tune_trees(owner: str) -> None:
    import xgboost as xgb
    from .boosting import matrix, parameters
    from .validation import training_rows

    train = matrix(*training_rows(owner))
    banks = BANKS if owner == "central" else (owner,)
    validation = [matrix(*read_split(bank, "validation")) for bank in banks]
    trials = defaultdict(dict)

    def test_sizes(index: int, budgets: tuple[int, ...]) -> None:
        recipe = TREE_CANDIDATES[index]
        for seed in SEEDS:
            model = xgb.train(parameters(recipe, seed), train, num_boost_round=max(budgets))
            for trees in budgets:
                curves = [validation_curve(data.get_label(), model.predict(data, iteration_range=(0, trees)))
                          for data in validation]
                trials[index, trees][seed] = np.mean(curves, axis=0)
            print(owner, index, seed, "done", flush=True)

    for index in range(len(TREE_CANDIDATES)):
        test_sizes(index, (60, 120, 210, 300, 450))
    best_index, size = max(trials, key=lambda key: np.mean(list(trials[key].values()), axis=0).max())
    if size == 450:
        test_sizes(best_index, (600, 750))
    record_selection("xgb_" + owner.replace(" ", ""), trials, TREE_CANDIDATES)


def main(stage: str) -> None:
    if stage == "nn_central":
        tune_network("central", CENTRAL_NETS)
    elif stage == "nn_local":
        for bank in BANKS:
            tune_network(bank, LOCAL_NETS)
    elif stage == "nn_federated":
        tune_federated_network()
    elif stage == "xgb_central":
        tune_trees("central")
    elif stage == "xgb_local":
        for bank in BANKS:
            tune_trees(bank)
    else:
        raise ValueError(f"Unknown search stage: {stage}")


if __name__ == "__main__":
    main(sys.argv[1])
