"""Screen tree budgets locally with the same client updates and Flower aggregation."""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
from flwr.app import ArrayRecord
from flwr.serverapp.strategy.strategy_utils import aggregate_bagging

from .boosting import matrix
from .tree_updates import continue_cycle, decode, grow_trees, start_trees
from .validation import BANKS, SEEDS, read_split, record_selection, training_rows, validation_curve

BAGGING = [
    dict(method="bagging", depth=5, eta=0.075, min_child_weight=5, l2=2),
    dict(method="bagging", depth=6, eta=0.055, min_child_weight=10, l2=4),
]


CYCLIC = [
    dict(method="cyclic", depth=5, eta=0.09, min_child_weight=5, l2=2, trees_per_turn=5),
    dict(method="cyclic", depth=7, eta=0.07, min_child_weight=10, l2=4, trees_per_turn=5),
]


def bagging_round(training: dict, shared: ArrayRecord, recipe: dict, step: int) -> ArrayRecord:
    """Every bank grows one tree from the same shared model."""
    combined = shared["0"].numpy().tobytes()
    for bank in BANKS:
        update = grow_trees(bank, training[bank], shared, recipe, step)
        combined = aggregate_bagging(combined, update["0"].numpy().tobytes())
    return ArrayRecord([np.frombuffer(combined, dtype=np.uint8)])


def tune(method: str) -> None:
    if method == "cyclic":
        candidates, budgets = CYCLIC, (12, 24, 42, 60, 90)
    elif method == "bagging":
        candidates, budgets = BAGGING, (20, 40, 60, 90)
    else:
        raise ValueError(f"Unknown strategy: {method}")

    training = {bank: matrix(*training_rows(bank)) for bank in BANKS}
    validation = [matrix(*read_split(bank, "validation")) for bank in BANKS]
    trials = defaultdict(dict)
    for index, config in enumerate(candidates):
        for seed in SEEDS:
            recipe = dict(config, seed=seed)
            _, shared = start_trees(recipe)
            for step in range(1, max(budgets) + 1):
                if method == "cyclic":
                    bank = BANKS[(step - 1) % len(BANKS)]
                    shared = continue_cycle(bank, training[bank], shared, recipe, step)
                else:
                    shared = bagging_round(training, shared, recipe, step)
                if step in budgets:
                    model = decode(shared)
                    curves = [validation_curve(data.get_label(), model.predict(data)) for data in validation]
                    trials[index, step][seed] = np.mean(curves, axis=0)
                    print(method, index, seed, step, model.num_boosted_rounds(), flush=True)
    record_selection("xgb_" + method, trials, candidates)


if __name__ == "__main__":
    tune(sys.argv[1])
