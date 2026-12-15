"""Choose SVM settings from validation rows. Run once before publishing the notebook."""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from .svm import design_matrix, initial_model, train_svm
from .validation import BANKS, SEEDS, rank_trials, read_split, record_selection, training_rows, validation_curve

# SVM margins can be negative. Zero is the standard decision boundary.
MARGINS = np.arange(-60, 61) / 50
CANDIDATES = [
    dict(loss="hinge", alpha=1e-5, learning_rate=0.01, use_bands=False),
    dict(loss="squared_hinge", alpha=1e-5, learning_rate=0.01, use_bands=False),
    dict(loss="hinge", alpha=1e-5, learning_rate=0.01, use_bands=True),
    dict(loss="squared_hinge", alpha=1e-5, learning_rate=0.01, use_bands=True),
    dict(loss="squared_hinge", alpha=1e-4, learning_rate=0.01, use_bands=True),
    dict(loss="squared_hinge", alpha=1e-5, learning_rate=0.003, use_bands=True),
]


def validation_data(banks, use_bands):
    data = []
    for bank in banks:
        features, labels = read_split(bank, "validation")
        data.append((design_matrix(features, use_bands), labels))
    return data


def mean_curve(model, validation):
    """Use one threshold for the participating banks. Give each bank equal weight."""
    curves = []
    for matrix, labels in validation:
        scores = model.margin(matrix)
        curves.append(validation_curve(labels, scores, MARGINS))
    return np.mean(curves, axis=0)


def tune_baseline(owner: str):
    features, labels = training_rows(owner)
    banks = BANKS if owner == "central" else (owner,)
    trials = defaultdict(dict)

    def compare(index, budgets):
        recipe = CANDIDATES[index]
        start = initial_model(recipe["use_bands"])
        matrix = design_matrix(features, start.use_bands)
        validation = validation_data(banks, start.use_bands)
        for epochs in budgets:
            for seed in SEEDS:
                model = train_svm(matrix, labels, start, recipe, epochs, seed)
                trials[index, epochs][seed] = mean_curve(model, validation)
        print(owner, "candidate", index, "epochs", budgets, flush=True)

    for index in range(len(CANDIDATES)):
        compare(index, (4, 12, 24))
    best = rank_trials(trials, MARGINS).iloc[0]
    if best.budget == 24:
        compare(int(best.candidate), (48,))
    name = "svm_" + owner.replace(" ", "")
    record_selection(name, trials, CANDIDATES, MARGINS)


def tune_federated():
    from .federation import simulate, svm_from_arrays

    candidates = [dict(config, method="svm", local_epochs=2) for config in CANDIDATES]
    budgets = (2, 4, 8, 12)
    validation = {bands: validation_data(BANKS, bands) for bands in (False, True)}
    trials = defaultdict(dict)

    def evaluate_round(recipe, step, arrays):
        if step in budgets:
            model = svm_from_arrays(arrays, recipe)
            curve = mean_curve(model, validation[model.use_bands])
            trials[recipe["candidate"], step][recipe["seed"]] = curve

    jobs = [
        dict(recipe, candidate=index, seed=seed, budget=max(budgets))
        for index, recipe in enumerate(candidates)
        for seed in SEEDS
    ]
    simulate(jobs, on_checkpoint=evaluate_round)
    record_selection("svm_federated", trials, candidates, MARGINS)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "central":
        tune_baseline("central")
    elif stage == "local":
        for bank in BANKS:
            tune_baseline(bank)
    elif stage == "federated":
        tune_federated()
    else:
        raise ValueError("Choose central, local or federated.")
