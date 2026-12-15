"""Compare predictions on paired test profiles within each bank."""
from __future__ import annotations

import numpy as np
import pandas as pd


def paired_intervals(labels, profiles, predictions: dict, repeats: int = 1000) -> dict:
    """Resample whole profiles. Every model sees the same sampled cases in each draw."""
    _, groups = np.unique(profiles, return_inverse=True)
    count = int(groups.max()) + 1
    # F1 = sum(2 * true positives) / sum(actual positives + predicted positives).
    # Store only these two counts per profile and method.
    columns = []
    for positive in predictions.values():
        columns.append(np.bincount(groups, weights=2 * labels * positive))
        columns.append(np.bincount(groups, weights=labels + positive))
    totals = np.column_stack(columns)
    random = np.random.default_rng(42)
    scores = np.empty((repeats, len(predictions)))
    for index in range(repeats):
        sample = random.integers(0, count, size=count)
        sums = totals[sample].sum(axis=0)
        scores[index] = sums[::2] / np.maximum(1, sums[1::2])
    local_index = list(predictions).index("local")
    changes = 100 * (scores - scores[:, [local_index]])
    bounds = np.quantile(changes, [0.025, 0.975], axis=0)
    return dict(zip(predictions, bounds.T))


def plot_changes(results: pd.DataFrame, folder) -> None:
    """Show the observed F1 change and its paired 95% bootstrap interval."""
    from matplotlib.figure import Figure
    from IPython import get_ipython
    from IPython.display import Image, display

    comparisons = results[~results.method.isin(["local", "central"])]
    colors = {"federated": "#006D68", "bagging": "#126391", "cyclic": "#A54F14"}
    names = {"federated": "FedAvg", "bagging": "Bagging", "cyclic": "Cyclic"}
    methods = comparisons.method.unique()
    figure = Figure(figsize=(8, 3.2), layout="constrained")
    axis = figure.subplots()
    axis.axvline(0, color="#394957", linewidth=1.1)
    for position, method in enumerate(methods):
        rows = comparisons[comparisons.method == method]
        vertical = np.arange(len(rows)) + (position - (len(methods) - 1) / 2) * 0.30
        axis.hlines(vertical, rows.lower_pp, rows.upper_pp, color=colors[method], linewidth=2)
        axis.scatter(rows.change_pp, vertical, color=colors[method], s=48, label=names[method], zorder=3)
    axis.set_yticks(range(comparisons.bank.nunique()), comparisons.bank.unique())
    axis.set_ylim(comparisons.bank.nunique() - 0.4, -0.65)
    axis.set_xlabel("F1 difference from the local model (percentage points)")
    axis.set_title("Does shared training help?", loc="left", weight="bold", pad=18)
    axis.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncol=len(methods), frameon=False)
    axis.spines[["top", "left", "right"]].set_visible(False)
    axis.grid(axis="x", alpha=0.15)
    figure.savefig(folder / "f1_change.png", dpi=150)
    if get_ipython() is not None:
        display(Image(filename=str(folder / "f1_change.png"), width=800))
