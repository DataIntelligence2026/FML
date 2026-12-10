"""Shared data contract for the Bank A/B/C federated project.

The module is intentionally small: it loads the raw CSVs, applies the audited
cleaning/feature rules, creates the profile-hash split, and saves the processed
matrices for the notebooks. No model code lives here.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher

PRACTICAL_DIR = Path(__file__).resolve().parent
DATA_DIR = PRACTICAL_DIR / "dataset"
ARTIFACT_DIR = PRACTICAL_DIR / "artifacts"
PROCESSED_DIR = ARTIFACT_DIR / "processed"
AUDIT_DIR = ARTIFACT_DIR / "audit"
MODEL_DIR = ARTIFACT_DIR / "models"
PREDICTION_DIR = ARTIFACT_DIR / "predictions"
FIGURE_DIR = ARTIFACT_DIR / "figures"
RESULTS_DIR = ARTIFACT_DIR / "results"

BANKS = {
    "Bank A": "BankA.csv",
    "Bank B": "BankB.csv",
    "Bank C": "BankC.csv",
}

TARGET = "income"
NUMERIC = ["age", "educational-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "marital-status", "occupation", "relationship"]
AUDIT = ["race", "gender", "native-country"]
CATEGORICAL_ALL = CATEGORICAL + ["education"] + AUDIT
PROFILE_COLUMNS = NUMERIC + CATEGORICAL_ALL

HASH_DIM = 256
SCALE = np.array([100.0, 16.0, 12.0, 12.0, 100.0], dtype=np.float32)
SPLIT_BUCKETS = {"train": (0, 70), "validation": (70, 85), "test": (85, 100)}

_HASHER = FeatureHasher(n_features=HASH_DIM, input_type="string", alternate_sign=False)
_NUMERIC_FEATURE_NAMES = [
    "age_scaled",
    "education_scaled",
    "log_capital_gain_scaled",
    "log_capital_loss_scaled",
    "hours_scaled",
] + [f"{column}_missing" for column in NUMERIC] + ["has_capital_gain", "has_capital_loss"]
FEATURE_NAMES = _NUMERIC_FEATURE_NAMES + [f"category_hash_{index:03d}" for index in range(HASH_DIM)]


def _ensure_dirs() -> None:
    for directory in (PROCESSED_DIR, AUDIT_DIR, MODEL_DIR, PREDICTION_DIR, FIGURE_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _read_strings(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        frame[column] = frame[column].astype("string").str.strip()
        frame[column] = frame[column].replace({"": pd.NA, "?": pd.NA, "*": pd.NA})
    return frame


def load_bank(bank: str) -> pd.DataFrame:
    """Load and validate one raw bank file. Returns a cleaned frame."""
    frame = pd.read_csv(DATA_DIR / BANKS[bank], skipinitialspace=True)
    expected = set(PROFILE_COLUMNS + ["institute", TARGET])
    if set(frame.columns) != expected:
        raise ValueError(f"{bank}: unexpected columns: {list(frame.columns)}")
    if not frame["institute"].eq(bank).all():
        raise ValueError(f"{bank}: unexpected institute values")

    frame = _read_strings(frame, PROFILE_COLUMNS + [TARGET])
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame[TARGET] = frame[TARGET].str.rstrip(".")
    if frame[TARGET].isna().any() or not frame[TARGET].isin(["<=50K", ">50K"]).all():
        raise ValueError(f"{bank}: missing or unknown income labels")
    return frame


def load_banks() -> dict[str, pd.DataFrame]:
    return {bank: load_bank(bank) for bank in BANKS}


def labels(frame: pd.DataFrame) -> np.ndarray:
    return frame[TARGET].eq(">50K").to_numpy(dtype=np.int64)


def profile_hashes(frame: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(frame[PROFILE_COLUMNS], index=False)


def split_frame(frame: pd.DataFrame, hashes: pd.Series) -> dict[str, pd.DataFrame]:
    bucket = hashes % 100
    splits = {}
    for name, (low, high) in SPLIT_BUCKETS.items():
        mask = (bucket >= low) & (bucket < high)
        splits[name] = frame.loc[mask].copy()
    if sum(len(part) for part in splits.values()) != len(frame):
        raise AssertionError("split sizes do not add up")
    for name, part in splits.items():
        if part.empty or part[TARGET].nunique() != 2:
            raise ValueError(f"split {name} is empty or single-class")
    return splits


def fit_medians(train_frame: pd.DataFrame) -> np.ndarray:
    medians = train_frame[NUMERIC].median().fillna(0.0).to_numpy(dtype=np.float64)
    return medians.astype(np.float32)


def transform_features(frame: pd.DataFrame, medians: np.ndarray) -> sparse.csr_matrix:
    """Apply the audited per-bank transformation. The hasher is stateless."""
    values = frame[NUMERIC].to_numpy(dtype=np.float64)
    missing = np.isnan(values).astype(np.float32)
    positive_capital = (np.nan_to_num(values[:, [2, 3]]) > 0).astype(np.float32)

    values = np.where(np.isnan(values), medians.astype(np.float64), values)
    values[:, [2, 3]] = np.log1p(np.maximum(values[:, [2, 3]], 0.0))
    values = (values / SCALE).astype(np.float32)

    numeric = sparse.csr_matrix(np.column_stack([values, missing, positive_capital]))
    categories = frame[CATEGORICAL].astype("string").fillna("Unknown")
    tokens = (
        [f"{column}={value}" for column, value in zip(CATEGORICAL, row)]
        for row in categories.itertuples(index=False, name=None)
    )
    categorical = _HASHER.transform(tokens).astype(np.float32)
    return sparse.hstack([numeric, categorical], format="csr", dtype=np.float32)


def save_processed() -> dict:
    """Clean, split, transform and persist all banks. Returns the manifest."""
    _ensure_dirs()
    manifest: dict = {
        "rows": {},
        "positive_rate": {},
        "medians": {},
        "feature_names": FEATURE_NAMES,
        "hash_dim": HASH_DIM,
        "split_buckets": SPLIT_BUCKETS,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
    }
    for bank in BANKS:
        frame = load_bank(bank)
        hashes = profile_hashes(frame)
        splits = split_frame(frame, hashes)
        medians = fit_medians(splits["train"])
        manifest["medians"][bank] = medians.tolist()
        manifest["rows"][bank] = {}
        manifest["positive_rate"][bank] = {}

        for split, part in splits.items():
            matrix = transform_features(part, medians)
            target = labels(part)
            if matrix.shape != (len(target), len(FEATURE_NAMES)):
                raise AssertionError(f"{bank}/{split}: unexpected matrix shape {matrix.shape}")
            if not np.isfinite(matrix.data).all():
                raise AssertionError(f"{bank}/{split}: non-finite feature values")

            safe_bank = bank.replace(" ", "")
            sparse.save_npz(PROCESSED_DIR / f"{safe_bank}_{split}_X.npz", matrix)
            np.save(PROCESSED_DIR / f"{safe_bank}_{split}_y.npy", target)
            manifest["rows"][bank][split] = int(len(target))
            manifest["positive_rate"][bank][split] = float(target.mean())

        test_part = splits["test"]
        test_meta = test_part[AUDIT + [TARGET]].copy()
        test_meta["profile_hash"] = hashes.loc[test_part.index].astype("uint64").to_numpy()
        test_meta.to_csv(PROCESSED_DIR / f"{bank.replace(' ', '')}_test_meta.csv", index=False)

    (PROCESSED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_processed(bank: str, split: str) -> tuple[sparse.csr_matrix, np.ndarray]:
    safe_bank = bank.replace(" ", "")
    matrix = sparse.load_npz(PROCESSED_DIR / f"{safe_bank}_{split}_X.npz")
    target = np.load(PROCESSED_DIR / f"{safe_bank}_{split}_y.npy")
    return matrix, target


def load_test_meta(bank: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{bank.replace(' ', '')}_test_meta.csv", keep_default_na=False)


def load_manifest() -> dict:
    return json.loads((PROCESSED_DIR / "manifest.json").read_text())


def quality_tables(banks: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return quality, missing-value, cross-bank overlap and label-conflict tables."""
    quality_rows = []
    missing_rows = []
    conflicts = {}
    hash_sets = {}

    for bank, frame in banks.items():
        hashes = profile_hashes(frame)
        hash_sets[bank] = set(hashes)
        quality_rows.append(
            {
                "bank": bank,
                "rows": len(frame),
                "columns": frame.shape[1],
                "rows_with_missing_pct": 100 * frame[PROFILE_COLUMNS].isna().any(axis=1).mean(),
                "duplicate_rows": int(frame.duplicated().sum()),
                "duplicate_profiles": int(frame.duplicated(PROFILE_COLUMNS).sum()),
                "positive_rate": 100 * frame[TARGET].eq(">50K").mean(),
            }
        )
        missing_rows.append(
            {column: int(frame[column].isna().sum()) for column in PROFILE_COLUMNS}
        )
        audit = pd.DataFrame({"profile": hashes, TARGET: frame[TARGET]})
        conflicts[bank] = int(audit.groupby("profile")[TARGET].nunique().gt(1).sum())

    quality = pd.DataFrame(quality_rows).set_index("bank")
    missing = pd.DataFrame(missing_rows, index=list(banks)).T
    missing = missing.loc[missing.sum(axis=1) > 0]

    overlap_rows = []
    names = list(banks)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            overlap_rows.append(
                {
                    "bank_1": first,
                    "bank_2": second,
                    "shared_profiles": len(hash_sets[first] & hash_sets[second]),
                }
            )
    overlap = pd.DataFrame(overlap_rows)
    conflict_table = pd.Series(conflicts, name="profiles_with_both_labels").to_frame()
    return quality, missing, overlap, conflict_table


def check_split_leakage() -> None:
    """Assert no profile hash appears in two different split buckets."""
    seen: dict[str, set[int]] = {}
    for bank in BANKS:
        frame = load_bank(bank)
        hashes = profile_hashes(frame)
        splits = split_frame(frame, hashes)
        for name, part in splits.items():
            # Duplicate profiles may occur inside one split; that is a data
            # quality issue, not leakage. Only cross-split overlap is leakage.
            seen.setdefault(name, set()).update(hashes.loc[part.index].tolist())
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if seen[first] & seen[second]:
            raise AssertionError(f"profile leakage between {first} and {second}")
