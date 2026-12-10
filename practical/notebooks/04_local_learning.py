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
# # 04 — Local learning: one siloed model per bank
#
# **Question:** What can each bank do alone, without sharing anything?
#
# One `BankClient` is instantiated per bank. This is the no-collaboration baseline: each model
# sees only its own training split and is evaluated on its own test split.
#
# The class is imported from `practical/bank_client.py`; it is not redefined in this notebook.

# %%
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for candidate in (here, here.parent, here / "practical"):
    if (candidate / "bank_data.py").exists():
        sys.path.insert(0, str(candidate))
        break
else:
    raise RuntimeError("Run this notebook from practical/ or practical/notebooks/")

import bank_data as bd
from bank_client import BankClient, best_threshold, metrics_from_probs

pd.set_option("display.max_columns", 30)
bd.MODEL_DIR.mkdir(parents=True, exist_ok=True)
bd.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
bd.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Shared training configuration
#
# The local runs use the same hyperparameters and seed for every bank. Only the data differs.
# Early stopping uses that bank's validation split.

# %%
params = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 5,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
    "tree_method": "hist",
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_jobs": 4,
}
SEED = 42

# %% [markdown]
# ## 2. Train one client per bank
#
# The model object, the feature schema and the early-stopping logic are identical for all three
# clients. This is the "copy once, reuse everywhere" rule from the roadmap.

# %%
clients = {}
for bank in bd.BANKS:
    X_train, y_train = bd.load_processed(bank, "train")
    X_val, y_val = bd.load_processed(bank, "validation")
    client = BankClient(
        bank,
        X_train,
        y_train,
        params=params,
        seed=SEED,
        feature_names=bd.FEATURE_NAMES,
    )
    client.fit(eval_set=[(X_val, y_val)], early_stopping_rounds=40)
    clients[bank] = client
    print(
        f"{bank}: rows={client.num_examples:,}, trees={client.num_trees}, "
        f"best_iteration={client.best_iteration}, classes={client.class_counts.tolist()}"
    )

# %% [markdown]
# ## 3. Evaluate each bank on its own test split
#
# Thresholds are tuned on each bank's validation split. Reporting both the tuned threshold and
# 0.5 makes the choice visible instead of hiding it.

# %%
rows = []
metrics = {}
probabilities = {}
for bank, client in clients.items():
    X_val, y_val = bd.load_processed(bank, "validation")
    X_test, y_test = bd.load_processed(bank, "test")

    val_probs = client.predict_proba(X_val)
    threshold, val_f1 = best_threshold(y_val, val_probs)
    test_probs = client.predict_proba(X_test)
    probabilities[bank] = test_probs

    tuned = metrics_from_probs(test_probs, y_test, threshold)
    default = metrics_from_probs(test_probs, y_test, 0.5)
    metrics[bank] = {
        "threshold": threshold,
        "validation_f1": val_f1,
        "tuned": tuned,
        "default_0.5": default,
        "num_trees": client.num_trees,
        "best_iteration": client.best_iteration,
        "num_examples": client.num_examples,
    }
    rows.append(
        {
            "bank": bank,
            "threshold": threshold,
            "trees": client.num_trees,
            "f1_tuned": tuned["f1"],
            "f1_default": default["f1"],
            "precision_tuned": tuned["precision"],
            "recall_tuned": tuned["recall"],
            "roc_auc": tuned["roc_auc"],
            "pr_auc": tuned["pr_auc"],
            "brier": tuned["brier"],
        }
    )

local_table = pd.DataFrame(rows).set_index("bank")
display(local_table.round(4))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
local_table[["f1_tuned", "f1_default"]].plot.bar(ax=axes[0], color=["#2874A6", "#95A5A6"])
axes[0].set(title="Local-only F1", ylabel="F1", xlabel="")
local_table[["precision_tuned", "recall_tuned"]].plot.bar(ax=axes[1], color=["#17A589", "#C0392B"])
axes[1].set(title="Local-only precision / recall (tuned)", ylabel="score", xlabel="")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "04_local_metrics.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Save models and results
#
# The saved JSON models are the inputs to the federated merge. The meta file next to each model
# stores the bank name, parameters, feature list and row count.

# %%
paths = {}
for bank, client in clients.items():
    path = client.save(bd.MODEL_DIR / f"local_{bank.replace(' ', '')}.json")
    paths[bank] = str(path)

np.savez(bd.PREDICTION_DIR / "local_test_probs.npz", **probabilities)
result = {
    "model": "local_xgboost",
    "seed": SEED,
    "params": params,
    "banks": metrics,
    "model_paths": paths,
}
(bd.RESULTS_DIR / "local_metrics.json").write_text(json.dumps(result, indent=2))
print("Saved local models:", list(paths.values()))
print("Saved:", bd.RESULTS_DIR / "local_metrics.json")

# %% [markdown]
# ## 5. Reading the result
#
# The banks have different positive rates and different difficulty. A single pooled number would
# hide that. The federated model must be compared per bank, not only on the pooled test set.
#
# Local-only is also the privacy reference: it shares nothing, so any federation gain has to be
# worth the model exchange.

# %%
print("Macro F1 (local-only):", round(local_table["f1_tuned"].mean(), 4))
print("Next: run 05_federated_learning.py")
