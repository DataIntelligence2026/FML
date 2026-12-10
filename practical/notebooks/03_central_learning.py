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
# # 03 — Central learning: pooled XGBoost baseline
#
# **Question:** How well can one XGBoost model do if it is allowed to see all three banks?
#
# This is the **upper bound**, not a deployable bank solution: it pools the local training
# splits. It uses the same `BankClient` class as the local and federated runs, so the only
# difference is the data and the federation step.
#
# The validation split chooses the threshold. The test split is touched once, at the end.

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
from bank_client import BankClient, best_threshold, metrics_from_probs

pd.set_option("display.max_columns", 30)
bd.MODEL_DIR.mkdir(parents=True, exist_ok=True)
bd.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
bd.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Pool the local training splits
#
# The split is already profile-disjoint, so pooling train/validation/test across banks is safe.
# The per-bank test slices are kept for the final per-bank report.

# %%
def pooled(split):
    matrices, targets, sizes = [], [], {}
    for bank in bd.BANKS:
        X, y = bd.load_processed(bank, split)
        matrices.append(X)
        targets.append(y)
        sizes[bank] = len(y)
    return sparse.vstack(matrices, format="csr"), np.concatenate(targets), sizes

X_train, y_train, train_sizes = pooled("train")
X_val, y_val, val_sizes = pooled("validation")
X_test, y_test, test_sizes = pooled("test")
print(f"train={X_train.shape}, validation={X_val.shape}, test={X_test.shape}")
print(f"positive rate: train={y_train.mean():.2%}, validation={y_val.mean():.2%}, test={y_test.mean():.2%}")

# %% [markdown]
# ## 2. Train the central model
#
# Fixed, documented hyperparameters with early stopping on the pooled validation split.
# No test data is used for tuning.

# %%
params = {
    "n_estimators": 600,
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

central = BankClient(
    "Central",
    X_train,
    y_train,
    params=params,
    seed=42,
    feature_names=bd.FEATURE_NAMES,
)
central.fit(eval_set=[(X_val, y_val)], early_stopping_rounds=40)
print(f"trees={central.num_trees}, best_iteration={central.best_iteration}")

# %% [markdown]
# ## 3. Choose the threshold on validation
#
# The positive class is 17–37% depending on the bank, so accuracy alone is misleading.
# F1 is the primary criterion; the tuned threshold is stored for every later comparison.

# %%
val_probs = central.predict_proba(X_val)
threshold, val_f1 = best_threshold(y_val, val_probs)
print(f"tuned threshold={threshold:.2f}, validation F1={val_f1:.4f}")

scan = pd.DataFrame(
    {
        "threshold": np.linspace(0.05, 0.95, 91),
    }
)
scan["f1"] = [
    metrics_from_probs(val_probs, y_val, value)["f1"] for value in scan["threshold"]
]
scan.to_csv(bd.RESULTS_DIR / "central_threshold_scan.csv", index=False)

fig, axis = plt.subplots(figsize=(7, 3.5))
axis.plot(scan["threshold"], scan["f1"], color="#2874A6")
axis.axvline(threshold, color="#C0392B", linestyle="--", label=f"chosen {threshold:.2f}")
axis.set(title="Validation F1 by decision threshold", xlabel="threshold", ylabel="F1")
axis.legend()
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "03_threshold.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Final test evaluation
#
# The test split is used once. Both the default 0.5 threshold and the validation-tuned threshold
# are reported, so the threshold effect is visible.

# %%
test_probs = central.predict_proba(X_test)
overall_tuned = metrics_from_probs(test_probs, y_test, threshold)
overall_default = metrics_from_probs(test_probs, y_test, 0.5)

per_bank_tuned = {}
per_bank_default = {}
offset = 0
for bank, size in test_sizes.items():
    bank_probs = test_probs[offset : offset + size]
    bank_y = y_test[offset : offset + size]
    per_bank_tuned[bank] = metrics_from_probs(bank_probs, bank_y, threshold)
    per_bank_default[bank] = metrics_from_probs(bank_probs, bank_y, 0.5)
    offset += size

display(pd.DataFrame({"tuned": overall_tuned, "default_0.5": overall_default}).round(4))
display(pd.DataFrame(per_bank_tuned).T.round(4))

# %%
central.save(bd.MODEL_DIR / "central.json")
np.savez(
    bd.PREDICTION_DIR / "central_test_probs.npz",
    **{
        bank: test_probs[sum(list(test_sizes.values())[:index]) : sum(list(test_sizes.values())[: index + 1])]
        for index, bank in enumerate(test_sizes)
    },
)

metrics = {
    "model": "central_xgboost",
    "seed": 42,
    "params": central.params,
    "num_trees": central.num_trees,
    "best_iteration": central.best_iteration,
    "threshold": threshold,
    "validation_f1": val_f1,
    "overall_tuned": overall_tuned,
    "overall_default": overall_default,
    "per_bank_tuned": per_bank_tuned,
    "per_bank_default": per_bank_default,
    "test_sizes": test_sizes,
}
(bd.RESULTS_DIR / "central_metrics.json").write_text(json.dumps(metrics, indent=2))
print("Saved:", bd.MODEL_DIR / "central.json")
print("Saved:", bd.RESULTS_DIR / "central_metrics.json")

# %% [markdown]
# ## 5. Which features drive the central model?
#
# Hashed categorical columns are less interpretable than the numeric block. The chart still shows
# whether the model relies on plausible signals or on a single artefact.

# %%
importance = pd.Series(central.model.feature_importances_, index=bd.FEATURE_NAMES).sort_values(ascending=False)
importance.head(20).to_csv(bd.RESULTS_DIR / "central_feature_importance.csv")

fig, axis = plt.subplots(figsize=(8, 5))
importance.head(15).sort_values().plot.barh(ax=axis, color="#2874A6")
axis.set(title="Central XGBoost — top 15 features by gain", xlabel="importance", ylabel="")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "03_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

display(importance.head(15).to_frame("importance").round(4))

# %% [markdown]
# ## 6. Reading the result
#
# The central model is the benchmark. The federated result is useful only if it stays close to
# this number without pooling raw data. The per-bank rows show whether one bank is much harder
# than the others.
#
# Remember: `income` is an income class from 1994 US census-like data. It is not a credit score
# and not a measure of financial health.

# %%
print("Central F1 (tuned):", round(overall_tuned["f1"], 4))
print("Central ROC-AUC (tuned):", round(overall_tuned["roc_auc"], 4))
print("Next: run 04_local_learning.py")
