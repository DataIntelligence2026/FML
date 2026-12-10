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
# # 01 — Data audit: Bank A, B and C
#
# **Question:** What is actually inside the three bank files before any model is trained?
#
# This notebook covers the "collect information" step of the Coverdale process. It checks
# schema, missing values, duplicate profiles, cross-bank overlap, label conflicts, class
# balance and the `education` / `educational-num` inconsistency.
#
# **No model is trained here.** The outputs are audit tables and figures that justify the
# decisions used by `02_data_processing.ipynb`.

# %%
from pathlib import Path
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

pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.figsize": (10, 4), "axes.grid": False})
bd.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
bd.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Load and clean
#
# Strings are stripped. `?`, `*` and empty strings become missing values. Numeric `0` stays a
# valid value: a capital value of zero is a recorded zero, not a missing marker.

# %%
banks = bd.load_banks()
for bank, frame in banks.items():
    print(f"{bank}: {frame.shape[0]:,} rows, {frame.shape[1]} columns")

# %% [markdown]
# ## 2. Data quality per bank
#
# `duplicate_profiles` counts rows that repeat a full profile. A repeated profile is **not**
# proof of the same person: the files have no customer ID. It is a warning that duplicates may
# overweight some rows, not a reason to delete them automatically.

# %%
quality, missing, overlap, conflicts = bd.quality_tables(banks)

quality.to_csv(bd.AUDIT_DIR / "quality.csv")
missing.to_csv(bd.AUDIT_DIR / "missing_values.csv")
overlap.to_csv(bd.AUDIT_DIR / "cross_bank_overlap.csv", index=False)
conflicts.to_csv(bd.AUDIT_DIR / "label_conflicts.csv")

display(quality.round(2))
display(missing.astype(int))
display(overlap)
display(conflicts)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
quality["positive_rate"].plot.bar(ax=axes[0], color=["#2874A6", "#17A589", "#AF7AC5"])
axes[0].set(title="Positive class share by bank", ylabel="% income >50K", xlabel="")
missing.plot.bar(ax=axes[1], color=["#2874A6", "#17A589", "#AF7AC5"])
axes[1].set(title="Missing values by field", ylabel="count", xlabel="")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "01_quality.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Class balance and bank size
#
# The banks are not equally sized and do not have the same positive rate. That is the realistic
# non-IID situation the federation has to handle.

# %%
target_summary = pd.DataFrame(
    {
        bank: {
            "rows": len(frame),
            "positive_rows": int(frame[bd.TARGET].eq(">50K").sum()),
            "positive_rate_pct": 100 * frame[bd.TARGET].eq(">50K").mean(),
            "majority_baseline_accuracy": frame[bd.TARGET].value_counts(normalize=True).max(),
        }
        for bank, frame in banks.items()
    }
).T
target_summary.to_csv(bd.AUDIT_DIR / "target_summary.csv")
display(target_summary.round(3))

# %% [markdown]
# ## 4. Numeric distributions
#
# Capital gain/loss are heavily skewed and mostly zero. `log1p` is used later. The other numeric
# fields are inspected for impossible ranges before scaling.

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for bank, frame in banks.items():
    axes[0].hist(frame["age"].dropna(), bins=30, alpha=0.45, label=bank)
    axes[1].hist(frame["hours-per-week"].dropna(), bins=30, alpha=0.45, label=bank)
    axes[2].hist(np.log1p(frame["capital-gain"].dropna()), bins=30, alpha=0.45, label=bank)
    axes[3].hist(frame["educational-num"].dropna(), bins=16, alpha=0.45, label=bank)
for axis, title in zip(axes, ["age", "hours per week", "log1p(capital gain)", "educational-num"]):
    axis.set_title(title)
    axis.set_xlabel(title)
    axis.set_ylabel("rows")
axes[0].legend()
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "01_numeric_distributions.png", dpi=150, bbox_inches="tight")
plt.show()

numeric_summary = pd.concat(
    {bank: frame[bd.NUMERIC].describe().T for bank, frame in banks.items()}, names=["bank"]
)
display(numeric_summary.round(2))

# %% [markdown]
# ## 5. Categorical fields
#
# Missing categories become `Unknown` during processing. The model uses four categorical fields;
# `race`, `gender` and `native-country` stay as audit fields and are not model inputs.

# %%
for column in bd.CATEGORICAL:
    table = pd.DataFrame(
        {bank: frame[column].fillna("Unknown").value_counts(normalize=True) for bank, frame in banks.items()}
    ).fillna(0)
    display(table.round(3).head(12))

fig, axis = plt.subplots(figsize=(10, 4))
workclass = pd.DataFrame(
    {bank: frame["workclass"].fillna("Unknown").value_counts(normalize=True) for bank, frame in banks.items()}
).fillna(0)
workclass.plot.bar(ax=axis)
axis.set(title="workclass share by bank", ylabel="share", xlabel="")
plt.tight_layout()
plt.savefig(bd.FIGURE_DIR / "01_workclass.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. `education` vs `educational-num`
#
# The two fields are not fully redundant. For example, `Bachelors` appears with more than one
# numeric code. The first model uses `educational-num` only and drops `education`.

# %%
education_mapping = (
    pd.concat(
        [frame[["education", "educational-num"]] for frame in banks.values()], ignore_index=True
    )
    .dropna()
    .drop_duplicates()
    .sort_values(["education", "educational-num"])
)
display(education_mapping.head(40))

inconsistent = (
    education_mapping.groupby("education")["educational-num"].nunique().sort_values(ascending=False)
)
display(inconsistent.to_frame("distinct_numeric_values"))
print(f"education labels with more than one numeric code: {(inconsistent > 1).sum()}")

# %% [markdown]
# ## 7. Audit conclusions
#
# These are the decisions carried into processing:
#
# 1. **Split:** 70/15/15 by a deterministic profile hash, identical across banks. The test split
#    stays locked until the final evaluation.
# 2. **Duplicates:** keep them for the first run, but document them and add a deduplicated
#    sensitivity check before interpreting small metric differences.
# 3. **Features:** five numeric fields, four categorical fields, numeric missing indicators,
#    capital-occurrence flags and a shared 256-column hasher.
# 4. **Excluded:** `education` (inconsistent), `institute` (client ID), `race`, `gender`,
#    `native-country` (audit only).
# 5. **Target:** `income >50K`. It is an income class, not a financial-health or credit score.

# %%
print("Audit tables saved to:", bd.AUDIT_DIR)
print("Figures saved to:", bd.FIGURE_DIR)
print("Next: run 02_data_processing.py")
