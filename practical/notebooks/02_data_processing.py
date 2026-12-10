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
# # 02 — Data processing: cleaning, features and splits
#
# **Question:** How do the three raw files become three local, compatible feature matrices?
#
# This notebook applies the decisions from the audit and writes the shared artifacts:
#
# - deterministic 70/15/15 profile-hash split, identical across banks
# - per-bank numeric medians fitted on that bank's training split only
# - shared 256-column hashing configuration for categorical fields
# - processed `X`/`y` files and a test metadata file for later fairness slices
#
# The transformation is local to each bank. No raw data is pooled here.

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

# %% [markdown]
# ## 1. Build the artifacts
#
# The function below is the single processing contract used by every later notebook.
# It cleans the raw files, hashes profiles for the split, fits medians per bank and transforms
# each split. Rerunning it overwrites the generated files.

# %%
bd.check_split_leakage()
manifest = bd.save_processed()
print("Processing complete.")
print(json.dumps({"rows": manifest["rows"], "positive_rate": manifest["positive_rate"]}, indent=2))

# %% [markdown]
# ## 2. Split manifest
#
# Row counts can differ from exact 70/15/15 because duplicate profiles share a bucket.
# The split is by profile, not by row, so no profile crosses splits.

# %%
split_rows = []
for bank, splits in manifest["rows"].items():
    total = sum(splits.values())
    for split, rows in splits.items():
        split_rows.append(
            {
                "bank": bank,
                "split": split,
                "rows": rows,
                "row_pct": 100 * rows / total,
                "positive_rate_pct": 100 * manifest["positive_rate"][bank][split],
            }
        )
split_table = pd.DataFrame(split_rows)
split_table.to_csv(bd.PROCESSED_DIR / "split_manifest.csv", index=False)
display(split_table.round(2))

# %% [markdown]
# ## 3. Matrix check
#
# Every bank must produce the same number of features in the same order. The shared hasher is
# the contract; the numeric columns have fixed positions.

# %%
summary_rows = []
matrices = {}
for bank in bd.BANKS:
    for split in ("train", "validation", "test"):
        X, y = bd.load_processed(bank, split)
        matrices[(bank, split)] = (X, y)
        summary_rows.append(
            {
                "bank": bank,
                "split": split,
                "rows": X.shape[0],
                "features": X.shape[1],
                "matrix_MB": (X.data.nbytes + X.indices.nbytes + X.indptr.nbytes) / 1024**2,
                "positive_rate_pct": 100 * y.mean(),
            }
        )

summary = pd.DataFrame(summary_rows)
summary.to_csv(bd.PROCESSED_DIR / "matrix_summary.csv", index=False)
display(summary.round(2))

assert summary["features"].nunique() == 1, "Feature dimensions differ between banks"
assert (summary["features"] == len(bd.FEATURE_NAMES)).all()
for (bank, split), (X, y) in matrices.items():
    assert X.shape == (len(y), len(bd.FEATURE_NAMES)), (bank, split, X.shape)
    assert np.isfinite(X.data).all(), (bank, split)
    assert set(np.unique(y)) == {0, 1}, (bank, split)
print(f"All matrices use {len(bd.FEATURE_NAMES)} features. Pipeline checks passed.")

# %% [markdown]
# ## 4. Transformation contract
#
# A row with a missing numeric value and an unseen category must still produce the same shape.
# This is what allows a later bank to use the model without changing the feature layout.

# %%
probe = bd.load_bank("Bank A").head(1).copy()
probe.loc[:, "occupation"] = "__unseen_occupation__"
probe.loc[:, "workclass"] = pd.NA
probe.loc[:, "capital-gain"] = np.nan
medians_a = np.array(manifest["medians"]["Bank A"], dtype=np.float32)
transformed = bd.transform_features(probe, medians_a)
assert transformed.shape == (1, len(bd.FEATURE_NAMES))
assert np.isfinite(transformed.data).all()
assert transformed[0, bd.FEATURE_NAMES.index("capital-gain_missing")] == 1
print("Unknown category and missing capital value handled without schema change.")

# %% [markdown]
# ## 5. Output contract for later notebooks
#
# | Artifact | Used by |
# |---|---|
# | `artifacts/processed/BankA_{split}_X.npz` | 03, 04, 05, 06 |
# | `artifacts/processed/BankA_{split}_y.npy` | 03, 04, 05, 06 |
# | `artifacts/processed/BankA_test_meta.csv` | 06 (fairness slices) |
# | `artifacts/processed/manifest.json` | all later notebooks |
#
# The medians and feature list are in the manifest. Nothing in this folder is model output.

# %%
print("Processed artifacts:", bd.PROCESSED_DIR)
print("Next: run 03_central_learning.py")
