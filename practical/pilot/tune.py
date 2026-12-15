"""Run from the FML root with python -m practical.pilot.tune STAGE."""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from .validation import BANKS, SEEDS, rank_trials, read_split, record_selection, validation_curve

CENTRAL_NETS = [
    dict(hidden=[64, 32], dropout=0.15, lr=0.003, batch=2048),
    dict(hidden=[128, 64], dropout=0.20, lr=0.002, batch=2048),
    dict(hidden=[96, 48], dropout=0.08, lr=0.0015, batch=1024),
]


def network_curve(model, validation) -> np.ndarray:
    """Give each participating bank the same weight at each threshold."""
    from .networks import probabilities

    curves = []
    for features, labels in validation:
        scores = probabilities(model, features)
        curves.append(validation_curve(labels, scores))
    return np.mean(curves, axis=0)


def tune_network(owner: str, candidates: list[dict]) -> None:
    import torch
    from .networks import new_network, train_epochs, training_tensors

    torch.set_num_threads(1)
    data = training_tensors(owner)
    banks = BANKS if owner == "central" else (owner,)
    validation = [read_split(bank, "validation") for bank in banks]
    trials = defaultdict(dict)

    def run_trial(index: int, seed: int, budgets: tuple[int, ...]) -> None:
        def record_epoch(epoch, model):
            if epoch in budgets:
                trials[index, epoch][seed] = network_curve(model, validation)

        recipe = candidates[index]
        model = new_network(recipe, seed)
        train_epochs(model, data, recipe, epochs=max(budgets), seed=seed, on_epoch=record_epoch)
        print(owner, index, seed, "done", flush=True)

    for index in range(len(candidates)):
        for seed in SEEDS:
            run_trial(index, seed, (4, 8, 12, 16))

    # If the winner hits the limit, check whether two longer runs help.
    best = rank_trials(trials).iloc[0]
    if best.budget == 16:
        for seed in SEEDS:
            run_trial(int(best.candidate), seed, (24, 32))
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
    from .networks import new_network

    torch.set_num_threads(1)
    validation = [read_split(bank, "validation") for bank in BANKS]
    trials = defaultdict(dict)

    def evaluate(recipe, step, arrays):
        if step in (3, 5, 8, 10):
            model = new_network(recipe, recipe["seed"])
            set_parameters(model, arrays.to_numpy_ndarrays())
            trials[recipe["candidate"], step][recipe["seed"]] = network_curve(model, validation)

    jobs = [
        dict(recipe, seed=seed, candidate=index, budget=10)
        for index, recipe in enumerate(FEDERATED_NETS)
        for seed in SEEDS
    ]
    simulate(jobs, evaluate)
    record_selection("nn_federated", trials, FEDERATED_NETS)


TREE_CANDIDATES = [
    dict(depth=4, eta=0.12, min_child_weight=5, l2=2),
    dict(depth=6, eta=0.09, min_child_weight=10, l2=4),
    dict(depth=8, eta=0.06, min_child_weight=15, l2=6),
]


def tune_trees(owner: str) -> None:
    from .boosting import add_trees, matrix
    from .validation import training_rows

    train = matrix(*training_rows(owner))
    banks = BANKS if owner == "central" else (owner,)
    validation = [matrix(*read_split(bank, "validation")) for bank in banks]
    trials = defaultdict(dict)

    def run_trial(index: int, seed: int, budgets: tuple[int, ...]) -> None:
        recipe = TREE_CANDIDATES[index]
        model = add_trees(train, recipe, seed, count=max(budgets))
        for trees in budgets:
            curves = []
            for data in validation:
                scores = model.predict(data, iteration_range=(0, trees))
                curves.append(validation_curve(data.get_label(), scores))
            trials[index, trees][seed] = np.mean(curves, axis=0)
        print(owner, index, seed, "done", flush=True)

    for index in range(len(TREE_CANDIDATES)):
        for seed in SEEDS:
            run_trial(index, seed, (60, 120, 210, 300, 450))
    best = rank_trials(trials).iloc[0]
    if best.budget == 450:
        for seed in SEEDS:
            run_trial(int(best.candidate), seed, (600, 750))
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
