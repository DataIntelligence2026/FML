"""Use validation F1 to select one training recipe. Keep the test split closed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from practical import bank_data

BANKS = tuple(bank_data.BANKS)
SEEDS = (42, 137, 2026)
FINAL_SEED = SEEDS[0]  # Chosen before the search. Never select the best seed.
THRESHOLDS = np.arange(10, 81) / 100
RECORDS = Path(__file__).parent / "selection"


def read_split(bank: str, split: str) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Check the contract with notebook 02 before training or scoring."""
    try:
        manifest = bank_data.load_manifest()
        features, labels = bank_data.load_processed(bank, split)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Run notebook 02 to prepare the {bank} {split} split.") from error
    if manifest["feature_names"] != bank_data.FEATURE_NAMES:
        raise ValueError("Check the feature names and order in notebook 02.")
    count = manifest["rows"][bank][split]
    if features.shape != (count, len(bank_data.FEATURE_NAMES)) or labels.shape != (count,):
        raise ValueError(f"{bank} {split}: inconsistent row or column count")
    if not np.isfinite(features.data).all() or set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"{bank} {split}: expected finite inputs and both binary labels")
    return features, labels


def training_rows(owner: str):
    if owner in BANKS:
        return read_split(owner, "train")
    if owner != "central":
        raise ValueError("Only the central benchmark may pool training data.")
    features, labels = zip(*(read_split(bank, "train") for bank in BANKS))
    return sparse.vstack(features, format="csr"), np.concatenate(labels)


def validation_curve(
    labels: np.ndarray, scores: np.ndarray, thresholds: np.ndarray = THRESHOLDS
) -> np.ndarray:
    """One F1 per threshold. A prediction at the threshold is positive."""
    if not np.isfinite(scores).all() or scores.shape != labels.shape:
        raise ValueError("Check validation predictions.")
    actual = labels.astype(bool, copy=False)
    actual_count = np.count_nonzero(actual)
    curve = []
    for threshold in thresholds:
        # Use the same scalar type as the threshold loaded from JSON for the final model.
        predicted = scores >= float(threshold)
        true_positives = np.count_nonzero(predicted & actual)
        predicted_count = np.count_nonzero(predicted)
        curve.append(2 * true_positives / (actual_count + predicted_count))
    return np.array(curve)


def rank_trials(trials: dict, thresholds: np.ndarray = THRESHOLDS) -> pd.DataFrame:
    """Average over seeds first. A shared model uses one threshold across banks."""
    rows = []
    for (index, budget), runs in trials.items():
        if set(runs) != set(SEEDS):
            raise ValueError("The search is incomplete.")
        curves = np.stack([runs[seed] for seed in SEEDS])
        best = curves.mean(axis=0).argmax()
        scores = curves[:, best]
        rows.append({
            "candidate": index, "budget": budget, "threshold": thresholds[best],
            "validation_f1": scores.mean(), "seed_sd": scores.std(ddof=1),
            **{f"seed_{seed}": score for seed, score in zip(SEEDS, scores)},
        })
    # Prefer the shorter run if two configurations tie.
    return pd.DataFrame(rows).sort_values(["validation_f1", "budget"], ascending=[False, True])


def record_selection(
    name: str, trials: dict, configurations: list[dict], thresholds: np.ndarray = THRESHOLDS
) -> dict:
    table = rank_trials(trials, thresholds)
    winner = table.iloc[0]
    recipe = dict(
        configurations[int(winner.candidate)],
        budget=int(winner.budget),
        threshold=float(winner.threshold),
        seed=FINAL_SEED,
    )
    RECORDS.mkdir(exist_ok=True)
    table.to_csv(RECORDS / f"{name}.csv", index=False, float_format="%.9f")
    (RECORDS / f"{name}.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(name, recipe, f"validation F1 = {winner.validation_f1:.5f} +/- {winner.seed_sd:.5f}", flush=True)
    return recipe


def selected(name: str) -> dict:
    return json.loads((RECORDS / f"{name}.json").read_text(encoding="utf-8"))


def selection_table(names: list[str]) -> pd.DataFrame:
    rows = {}
    for name in names:
        table = pd.read_csv(RECORDS / f"{name}.csv")
        rows[name] = table.iloc[0][["budget", "threshold", "validation_f1", "seed_sd"]]
    return pd.DataFrame.from_dict(rows, orient="index").astype({"budget": int}).round(5)
