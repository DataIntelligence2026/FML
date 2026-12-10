# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python (FML venv)
#     language: python
#     name: fml
# ---

# %% [markdown]
# # 05 — Federated learning: tree merge across three banks
#
# **Question:** Can the three local models be combined into one model without pooling raw data?
#
# This is the federation step. Each bank keeps its own model. The server receives the local
# tree ensembles and computes a **weighted average of their raw margins**:
#
# ```text
# global_margin(x) = sum_i (rows_i / total_rows) * local_margin_i(x)
# ```
#
# This is the same tree-merge idea as `theoretical/federated_tree.py`. It is **not** SecureBoost,
# not secure aggregation and not differential privacy: tree structures are exchanged in this
# simulation. The notebook calls the merge directly because Flower's FedAvg is designed for
# parameter vectors, not tree ensembles. A Flower transport could wrap the same merge later.
#
# **Rounds:** in each simulated round the server adds another block of trees per client,
# re-merges the current ensembles and evaluates. The x-axis is the tree budget per bank, not
# wall-clock time.

# %%
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy import sparse

here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for candidate in (here, here.parent, here / "practical"):
    if (candidate / "bank_data.py").exists():
        sys.path.insert(0, str(candidate))
        break
else:
    raise RuntimeError("Run this notebook from practical/ or practical/notebooks/")

import bank_data as bd
from bank_client import BankClient, MergedTreeModel, best_threshold, metrics_from_probs

pd.set_option("display.max_columns", 30)
bd.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
bd.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
bd.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Load the local models
#
# The federated run starts from the models trained in notebook 04. No raw rows are loaded from
# another bank; only the serialized local models and their row counts are used by the server.

# %%
clients = {}
client_paths = {}
for bank in bd.BANKS:
    path = bd.MODEL_DIR / f"local_{bank.replace(' ', '')}.json"
    clients[bank] = BankClient.load(path)
    client_paths[bank] = str(path)
    print(f"{bank}: {clients[bank].num_examples:,} rows, {clients[bank].num_trees} trees")

weights = [clients[bank].num_examples for bank in bd.BANKS]
print("weights:", dict(zip(clients, weights)))

# %% [markdown]
# ## 2. Pooled validation and test sets for the simulation
#
# In a real deployment the server would not hold a pooled test set. Here it is the only way to
# compare all models on the same rows. The split is profile-disjoint, so this is a valid
# simulation evaluation. Per-bank metrics are reported separately in notebook 06.

# %%
def pooled(split):
    matrices, targets, sizes = [], [], {}
    for bank in bd.BANKS:
        X, y = bd.load_processed(bank, split)
        matrices.append(X)
        targets.append(y)
        sizes[bank] = len(y)
    return sparse.vstack(matrices, format="csr"), np.concatenate(targets), sizes

X_val, y_val, val_sizes = pooled("validation")
X_test, y_test, test_sizes = pooled("test")
print(f"validation={X_val.shape}, test={X_test.shape}")

# %% [markdown]
# ## 3. Simulate federation rounds
#
# The local models have 400 trees each. The server starts with 50 trees per client and adds
# another block until the full ensemble is merged. For every budget it tunes the decision
# threshold on the pooled validation split, then records the test metrics.

# %%
merged = MergedTreeModel(list(clients.values()), weights)
max_trees = merged.max_trees
rounds = [value for value in (50, 100, 150, 200, 250, 300, 350, 400) if value <= max_trees]
if max_trees not in rounds:
    rounds.append(max_trees)

history = []
for n_trees in rounds:
    val_probs = merged.predict_proba(X_val, n_trees=n_trees)
    threshold, validation_f1 = best_threshold(y_val, val_probs)
    test_probs = merged.predict_proba(X_test, n_trees=n_trees)
    scores = metrics_from_probs(test_probs, y_test, threshold)
    history.append(
        {
            "trees_per_client": n_trees,
            "threshold": threshold,
            "validation_f1": validation_f1,
            **scores,
        }
    )
    print(
        f"trees={n_trees:>3}  threshold={threshold:.2f}  "
        f"val_f1={validation_f1:.4f}  test_f1={scores['f1']:.4f}  roc_auc={scores['roc_auc']:.4f}"
    )

history_table = pd.DataFrame(history)
history_table.to_csv(bd.RESULTS_DIR / "federated_rounds.csv", index=False)
display(history_table.round(4))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history_table["trees_per_client"], history_table["f1"], marker="o", color="#2874A6")
axes[0].set(title="Federated F1 by tree budget", xlabel="trees per client", ylabel="F1")
axes[1].plot(history_table["trees_per_client"], history_table["roc_auc"], marker="o", color="#17A589")
axes[1].set(title="Federated ROC-AUC by tree budget", xlabel="trees per client", ylabel="ROC-AUC")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "05_federated_rounds.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Final per-bank evaluation
#
# The final model uses all trees and the threshold from the last round. Each bank is evaluated
# on its own test split.

# %%
final_threshold = float(history_table.iloc[-1]["threshold"])
final_trees = int(history_table.iloc[-1]["trees_per_client"])
per_bank = {}
federated_probs = {}
for bank in bd.BANKS:
    X, y = bd.load_processed(bank, "test")
    probs = merged.predict_proba(X, n_trees=final_trees)
    federated_probs[bank] = probs
    per_bank[bank] = metrics_from_probs(probs, y, final_threshold)

per_bank_table = pd.DataFrame(per_bank).T
display(per_bank_table.round(4))

# %% [markdown]
# ## 5. Weighted vs unweighted merge
#
# The weighted merge gives larger banks more influence. The unweighted merge gives every bank
# the same vote. Which is better is an empirical question, not a default.

# %%
unweighted = MergedTreeModel(list(clients.values()), [1.0] * len(clients))
unweighted_val = unweighted.predict_proba(X_val, n_trees=final_trees)
unweighted_threshold, unweighted_val_f1 = best_threshold(y_val, unweighted_val)
unweighted_test = unweighted.predict_proba(X_test, n_trees=final_trees)
unweighted_metrics = metrics_from_probs(unweighted_test, y_test, unweighted_threshold)

comparison = pd.DataFrame(
    {
        "weighted_by_rows": history_table.iloc[-1][
            ["threshold", "validation_f1", "f1", "precision", "recall", "roc_auc", "pr_auc", "brier"]
        ],
        "unweighted": {
            "threshold": unweighted_threshold,
            "validation_f1": unweighted_val_f1,
            "f1": unweighted_metrics["f1"],
            "precision": unweighted_metrics["precision"],
            "recall": unweighted_metrics["recall"],
            "roc_auc": unweighted_metrics["roc_auc"],
            "pr_auc": unweighted_metrics["pr_auc"],
            "brier": unweighted_metrics["brier"],
        },
    }
)
display(comparison.round(4))

fig, axis = plt.subplots(figsize=(7, 3.6))
comparison.loc[["f1", "roc_auc", "pr_auc"]].plot.bar(ax=axis, color=["#2874A6", "#95A5A6"])
axis.set(title="Weighted vs unweighted tree merge", ylabel="score", xlabel="")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "05_weighted_vs_unweighted.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Save the federation artifacts
#
# The merged model is represented by its parts: client paths, weights and the tree budget.
# Notebook 06 can rebuild the same model from the manifest.

# %%
np.savez(bd.PREDICTION_DIR / "federated_test_probs.npz", **federated_probs)
manifest = {
    "aggregation": "weighted_margin_average",
    "client_paths": client_paths,
    "weights": dict(zip(clients, weights)),
    "n_trees": final_trees,
    "threshold": final_threshold,
    "rounds": rounds,
    "per_bank": per_bank,
    "weighted": history_table.iloc[-1].to_dict(),
    "unweighted": comparison["unweighted"].to_dict(),
}
(bd.RESULTS_DIR / "federated_metrics.json").write_text(json.dumps(manifest, indent=2))
print("Saved:", bd.RESULTS_DIR / "federated_metrics.json")
print("Final federated F1:", round(history_table.iloc[-1]["f1"], 4))
print("Next: run 06_evaluation.py")
