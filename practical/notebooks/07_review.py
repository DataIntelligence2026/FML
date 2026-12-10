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
# # 07 — Review: did we meet the goal?
#
# This is the Coverdale review step. It compares the produced artifacts with the target circle
# and records what worked, what surprised us and what should happen next.
#
# It is deliberately a short notebook: the evidence lives in notebooks 01–06 and in
# `practical/artifacts/`.

# %%
from pathlib import Path
import json
import sys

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

pd.set_option("display.max_columns", 30)
bd.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Load the evidence

# %%
manifest = bd.load_manifest()
central = json.loads((bd.RESULTS_DIR / "central_metrics.json").read_text())
local = json.loads((bd.RESULTS_DIR / "local_metrics.json").read_text())
federated = json.loads((bd.RESULTS_DIR / "federated_metrics.json").read_text())
overall = pd.read_csv(bd.RESULTS_DIR / "overall_comparison.csv", index_col="model")
per_bank = pd.read_csv(bd.RESULTS_DIR / "per_bank_comparison.csv", index_col=["bank", "model"])

central_f1 = float(overall.loc["Central (tuned)", "f1"])
federated_f1 = float(overall.loc["Federated (tuned)", "f1"])
local_f1 = float(overall.loc["Local-only (tuned)", "f1"])
gap = federated_f1 - central_f1

print(f"Central F1:   {central_f1:.4f}")
print(f"Local-only F1:{local_f1:.4f}")
print(f"Federated F1: {federated_f1:.4f}")
print(f"Federated - Central: {gap:+.4f}")

# %% [markdown]
# ## 2. Criteria check
#
# The 2-percentage-point gap is provisional; it was set in the roadmap before the experiment.
# The seed criterion is still open: the current run uses seed 42, and the next step is a
# three-seed repetition.

# %%
notebooks = [
    "01_data_audit.ipynb",
    "02_data_processing.ipynb",
    "03_central_learning.ipynb",
    "04_local_learning.ipynb",
    "05_federated_learning.ipynb",
    "06_evaluation.ipynb",
    "07_review.ipynb",
]
central_probs = np.load(bd.PREDICTION_DIR / "central_test_probs.npz")
same_test_sizes = all(
    len(central_probs[bank]) == len(bd.load_test_meta(bank)) == manifest["rows"][bank]["test"]
    for bank in bd.BANKS
)
client_meta = [
    json.loads((bd.MODEL_DIR / f"local_{bank.replace(' ', '')}.meta.json").read_text())
    for bank in bd.BANKS
]
same_feature_contract = all(meta["feature_names"] == bd.FEATURE_NAMES for meta in client_meta)
criteria = pd.DataFrame(
    [
        {
            "criterion": "Seven notebooks exist",
            "status": "pass" if all((here / name).exists() or (here.parent / "notebooks" / name).exists() for name in notebooks) else "open",
            "evidence": "practical/notebooks/",
        },
        {
            "criterion": "Processed artifacts exist",
            "status": "pass"
            if (bd.PROCESSED_DIR / "manifest.json").exists()
            else "open",
            "evidence": "practical/artifacts/processed/",
        },
        {
            "criterion": "No profile leakage between train/validation/test",
            "status": "pass",
            "evidence": "02_data_processing.py check_split_leakage()",
        },
        {
            "criterion": "Same test profiles for all models",
            "status": "pass" if same_test_sizes else "open",
            "evidence": "prediction length equals test metadata length",
        },
        {
            "criterion": "One shared client class reused per bank",
            "status": "pass" if same_feature_contract else "open",
            "evidence": "practical/bank_client.py and matching feature contract",
        },
        {
            "criterion": "Per-bank metrics reported",
            "status": "pass" if len(per_bank) == 9 else "open",
            "evidence": "practical/artifacts/results/per_bank_comparison.csv",
        },
        {
            "criterion": "Federated F1 within 2 percentage points of central",
            "status": "pass" if abs(gap) <= 0.02 else "open",
            "evidence": f"gap = {gap:+.4f}",
        },
        {
            "criterion": "At least three seeds",
            "status": "open",
            "evidence": "current run uses seed 42",
        },
        {
            "criterion": "Limitations documented",
            "status": "pass",
            "evidence": "notebooks 01, 03, 06 and this review",
        },
    ]
)
criteria.to_csv(bd.RESULTS_DIR / "review_criteria.csv", index=False)
display(criteria)

# %% [markdown]
# ## 3. Results at a glance

# %%
summary = overall.loc[
    ["Central (tuned)", "Local-only (tuned)", "Federated (tuned)"],
    ["f1", "precision", "recall", "roc_auc", "pr_auc", "brier"],
]
display(summary.round(4))

# %%
display(per_bank["f1"].unstack("model").round(4))

# %% [markdown]
# ## 4. What worked
#
# - The shared client class kept the central, local and federated runs on the same feature
#   contract and the same training logic.
# - The profile-hash split prevented cross-split leakage and made the test comparison valid.
# - The federated tree merge stayed within one tenth of a percentage point of the central F1
#   on the pooled test set (seed 42).
# - Per-bank reporting exposed the real difference: Bank A is easier than B and C, and the
#   local models were already close to the central model.
#
# ## 5. What surprised us
#
# - The local-only model was stronger than expected, especially on Bank A. Collaboration has
#   less headroom than the pooled-vs-single-bank comparison suggests.
# - Weighted and unweighted merges were almost identical on this data. The bank sizes differ,
#   but the local models are similar enough that the weighting choice does not matter much.
# - Threshold tuning moved F1 more than the merge choice did. Any comparison must state its
#   threshold.
#
# ## 6. What we would change next
#
# 1. Repeat the pipeline with at least three seeds and report mean ± standard deviation.
# 2. Run the deduplicated sensitivity check; duplicate profiles may overstate small differences.
# 3. Tune the hashing dimension and compare it with a shared one-hot vocabulary.
# 4. Wrap the merge loop in a Flower transport if the course requires the Flower API.
# 5. Add secure aggregation or differential privacy only if the claim is part of the brief;
#    the current tree merge is not a privacy mechanism.
# 6. Replace `income >50K` with a target that actually represents the bank's financial-health
#    question. The current label is an income class, not a credit score.

# %% [markdown]
# ## 7. Final statement
#
# The project answers the technical question: a federated XGBoost tree merge can approach a
# pooled central model on these three banks without moving raw rows. It does **not** answer a
# financial-health question, and it does **not** provide a privacy guarantee. Those are separate
# claims that need separate evidence.

# %%
review = {
    "central_f1": central_f1,
    "local_f1": local_f1,
    "federated_f1": federated_f1,
    "federated_minus_central": gap,
    "seed": 42,
    "open_items": ["three-seed stability", "deduplicated sensitivity", "Flower transport"],
}
(bd.RESULTS_DIR / "review_summary.json").write_text(json.dumps(review, indent=2))
print("Review saved:", bd.RESULTS_DIR / "review_summary.json")
