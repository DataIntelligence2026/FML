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
# # 06 — Evaluation: central vs local vs federated
#
# **Question:** What does federation buy, what does it cost, and where is it uneven?
#
# This notebook compares the three runs on the same test profiles:
#
# | Model | Sees | Deployable? |
# |---|---|---|
# | Central | all pooled training rows | no, it centralises data |
# | Local-only | one bank per model | yes, but no collaboration |
# | Federated | local models, merged margins | yes, the intended scenario |
#
# Metrics are reported overall and per bank. Fairness slices, calibration and model size are
# included because a single F1 number hides the interesting differences.

# %%
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.calibration import calibration_curve
from sklearn.metrics import f1_score, precision_score, recall_score

here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for candidate in (here, here.parent, here / "practical"):
    if (candidate / "bank_data.py").exists():
        sys.path.insert(0, str(candidate))
        break
else:
    raise RuntimeError("Run this notebook from practical/ or practical/notebooks/")

import bank_data as bd
from bank_client import metrics_from_predictions

pd.set_option("display.max_columns", 30)
bd.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
bd.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Load the three result sets

# %%
central_metrics = json.loads((bd.RESULTS_DIR / "central_metrics.json").read_text())
local_metrics = json.loads((bd.RESULTS_DIR / "local_metrics.json").read_text())
federated_metrics = json.loads((bd.RESULTS_DIR / "federated_metrics.json").read_text())

central_threshold = float(central_metrics["threshold"])
local_thresholds = {bank: float(local_metrics["banks"][bank]["threshold"]) for bank in bd.BANKS}
federated_threshold = float(federated_metrics["threshold"])

central_probs = np.load(bd.PREDICTION_DIR / "central_test_probs.npz")
local_probs = np.load(bd.PREDICTION_DIR / "local_test_probs.npz")
federated_probs = np.load(bd.PREDICTION_DIR / "federated_test_probs.npz")

y_by_bank = {bank: bd.load_processed(bank, "test")[1] for bank in bd.BANKS}
meta_by_bank = {bank: bd.load_test_meta(bank) for bank in bd.BANKS}
for bank in bd.BANKS:
    assert len(y_by_bank[bank]) == len(meta_by_bank[bank]) == len(central_probs[bank])

print("Thresholds:")
print("  central:", central_threshold)
print("  local:  ", local_thresholds)
print("  federated:", federated_threshold)

# %% [markdown]
# ## 2. Overall comparison
#
# "Tuned" uses each model's validation-selected threshold. "0.5" is the default. Reporting both
# prevents a threshold change from being confused with a modelling gain.

# %%
def concatenate(values: dict) -> np.ndarray:
    return np.concatenate([values[bank] for bank in bd.BANKS])

y_all = concatenate(y_by_bank)
central_all = concatenate(central_probs)
local_all = concatenate(local_probs)
federated_all = concatenate(federated_probs)

local_tuned_pred = np.concatenate(
    [(local_probs[bank] >= local_thresholds[bank]).astype(int) for bank in bd.BANKS]
)
local_default_pred = np.concatenate([(local_probs[bank] >= 0.5).astype(int) for bank in bd.BANKS])

rows = []
for name, probabilities, predicted, threshold in [
    ("Central (tuned)", central_all, (central_all >= central_threshold).astype(int), central_threshold),
    ("Central (0.5)", central_all, (central_all >= 0.5).astype(int), 0.5),
    ("Local-only (tuned)", local_all, local_tuned_pred, "per bank"),
    ("Local-only (0.5)", local_all, local_default_pred, 0.5),
    ("Federated (tuned)", federated_all, (federated_all >= federated_threshold).astype(int), federated_threshold),
    ("Federated (0.5)", federated_all, (federated_all >= 0.5).astype(int), 0.5),
]:
    scores = metrics_from_predictions(probabilities, y_all, predicted, threshold=threshold)
    rows.append({"model": name, **scores})

overall = pd.DataFrame(rows).set_index("model")
overall.to_csv(bd.RESULTS_DIR / "overall_comparison.csv")
display(overall.round(4))

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for axis, metric in zip(axes, ["f1", "roc_auc", "brier"]):
    overall[metric].plot.bar(ax=axis, color=["#2874A6", "#5DADE2", "#17A589", "#76D7C4", "#AF7AC5", "#D2B4DE"])
    axis.set(title=metric.upper(), ylabel=metric, xlabel="")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "06_overall_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Per-bank comparison
#
# This is the important table. A pooled average can hide a bank that federation helps or hurts.

# %%
rows = []
for bank in bd.BANKS:
    y = y_by_bank[bank]
    for model, probabilities, threshold in [
        ("Central", central_probs[bank], central_threshold),
        ("Local-only", local_probs[bank], local_thresholds[bank]),
        ("Federated", federated_probs[bank], federated_threshold),
    ]:
        predicted = (probabilities >= threshold).astype(int)
        scores = metrics_from_predictions(probabilities, y, predicted, threshold=threshold)
        rows.append({"bank": bank, "model": model, **scores})

per_bank = pd.DataFrame(rows).set_index(["bank", "model"])
per_bank.to_csv(bd.RESULTS_DIR / "per_bank_comparison.csv")
display(per_bank.round(4))

# %%
f1_table = per_bank["f1"].unstack("model")
fig, axis = plt.subplots(figsize=(8, 4))
f1_table.plot.bar(ax=axis, color=["#2874A6", "#17A589", "#AF7AC5"])
axis.set(title="F1 by bank and model", ylabel="F1", xlabel="")
axis.legend(title="")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "06_per_bank_f1.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Fairness slices
#
# `race` and `gender` are not model inputs. They are audit fields. The table shows whether the
# error rate differs across groups after the model is trained.

# %%
fairness_rows = []
for model, probabilities_by_bank, threshold_by_bank in [
    ("Central", central_probs, {bank: central_threshold for bank in bd.BANKS}),
    ("Local-only", local_probs, local_thresholds),
    ("Federated", federated_probs, {bank: federated_threshold for bank in bd.BANKS}),
]:
    for bank in bd.BANKS:
        meta = meta_by_bank[bank]
        y = y_by_bank[bank]
        probabilities = probabilities_by_bank[bank]
        threshold = threshold_by_bank[bank]
        predicted = (probabilities >= threshold).astype(int)
        for field in ("race", "gender"):
            for group in sorted(meta[field].astype(str).unique()):
                mask = meta[field].astype(str).to_numpy() == group
                if mask.sum() < 100:
                    continue
                group_y = y[mask]
                group_pred = predicted[mask]
                group_prob = probabilities[mask]
                fairness_rows.append(
                    {
                        "model": model,
                        "bank": bank,
                        "field": field,
                        "group": group,
                        "n": int(mask.sum()),
                        "positive_rate": float(group_y.mean()),
                        "precision": float(precision_score(group_y, group_pred, zero_division=0)),
                        "recall": float(recall_score(group_y, group_pred, zero_division=0)),
                        "f1": float(f1_score(group_y, group_pred, zero_division=0)),
                        "mean_probability": float(group_prob.mean()),
                    }
                )

fairness = pd.DataFrame(fairness_rows)
fairness.to_csv(bd.RESULTS_DIR / "fairness_slices.csv", index=False)
display(fairness.round(4).head(30))

# %%
for field in ("race", "gender"):
    subset = fairness[fairness["field"] == field]
    pivot = subset.groupby(["group", "model"])["f1"].mean().unstack("model")
    if pivot.empty:
        continue
    axis = pivot.plot.bar(figsize=(10, 4), color=["#2874A6", "#17A589", "#AF7AC5"])
    axis.set(title=f"Mean F1 by {field}", ylabel="F1", xlabel="")
    axis.legend(title="")
    plt.tight_layout()
    plt.savefig(bd.FIGURE_DIR / f"06_fairness_{field}.png", dpi=150, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 5. Calibration
#
# A model can rank well and still be badly calibrated. The reliability curve checks whether a
# predicted probability of 0.7 corresponds to roughly 70% positives.

# %%
fig, axis = plt.subplots(figsize=(6, 5))
for name, probabilities in [
    ("Central", central_all),
    ("Local-only", local_all),
    ("Federated", federated_all),
]:
    fraction_positive, mean_predicted = calibration_curve(
        y_all, probabilities, n_bins=10, strategy="quantile"
    )
    axis.plot(mean_predicted, fraction_positive, marker="o", label=name)
axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfect")
axis.set(title="Calibration on the pooled test set", xlabel="mean predicted probability", ylabel="observed positive rate")
axis.legend()
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "06_calibration.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Communication and model size
#
# The federated exchange is the sum of the local model files. The central model is one file.
# This is a rough cost proxy, not a network benchmark.

# %%
model_sizes = {}
for bank in bd.BANKS:
    path = bd.MODEL_DIR / f"local_{bank.replace(' ', '')}.json"
    model_sizes[bank] = path.stat().st_size / 1024**2
central_size = (bd.MODEL_DIR / "central.json").stat().st_size / 1024**2

size_table = pd.DataFrame(
    {
        "model": list(model_sizes) + ["Federated exchange"],
        "size_MB": list(model_sizes.values()) + [sum(model_sizes.values())],
        "trees": [local_metrics["banks"][bank]["num_trees"] for bank in bd.BANKS]
        + [sum(local_metrics["banks"][bank]["num_trees"] for bank in bd.BANKS)],
    }
).set_index("model")
size_table.loc["Central"] = [central_size, central_metrics["num_trees"]]
size_table = size_table.loc[["Bank A", "Bank B", "Bank C", "Federated exchange", "Central"]]
size_table.to_csv(bd.RESULTS_DIR / "model_sizes.csv")
display(size_table.round(3))

fig, axis = plt.subplots(figsize=(8, 4))
size_table["size_MB"].plot.bar(ax=axis, color=["#2874A6", "#17A589", "#AF7AC5", "#C0392B", "#7F8C8D"])
axis.set(title="Model size", ylabel="MB", xlabel="")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "06_model_sizes.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Reading the result
#
# The key comparison is **Federated (tuned) vs Central (tuned)**. If the gap is small, the
# federation is useful. If a single bank loses more than the others, the merge weighting is
# doing something that needs a decision.
#
# The limitations from the audit still apply: no customer ID, duplicate profiles, 1994
# census-like data, no real financial-health claim and no privacy guarantee.

# %%
central_f1 = float(overall.loc["Central (tuned)", "f1"])
federated_f1 = float(overall.loc["Federated (tuned)", "f1"])
print(f"Central F1:   {central_f1:.4f}")
print(f"Federated F1: {federated_f1:.4f}")
print(f"Gap:          {federated_f1 - central_f1:+.4f}")
print("Next: run 07_review.py")
