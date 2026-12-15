"""Verify the selected models on validation data before scoring any test rows."""
from __future__ import annotations

import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from practical.bank_data import ARTIFACT_DIR, FEATURE_NAMES, labels as income_labels, load_test_meta
from .uncertainty import paired_intervals
from .validation import BANKS, RECORDS, read_split, selected


def save_and_reload(model, family: str, recipe: dict, path: Path):
    """Load the checkpoint into a new model so the report uses the saved weights."""
    if family == "svm":
        from .svm import LinearSVM

        model.save(path)
        return LinearSVM.load(path)

    if family == "nn":
        import torch
        from .networks import new_network

        torch.save(model.state_dict(), path)
        restored = new_network(recipe, recipe["seed"])
        restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return restored.eval()

    import xgboost as xgb
    from .boosting import XGB_THREADS

    model.save_model(path)
    restored = xgb.Booster()
    restored.load_model(path)
    restored.set_param({"nthread": XGB_THREADS})
    return restored


def verify_models(family: str, models: dict, folder: Path, predict_scores) -> tuple[dict, dict]:
    """Check that saved predictions match the fit and F1 matches the selected seed."""
    validation = {bank: read_split(bank, "validation") for bank in BANKS}
    suffix = {"nn": ".pt", "xgb": ".ubj", "svm": ".npz"}[family]
    restored = {}
    settings = {}
    for owner, model in models.items():
        name = family + "_" + owner.replace(" ", "")
        recipe = selected(name)
        loaded = save_and_reload(model, family, recipe, folder / (name + suffix))

        # Local models use their bank's score. Each bank has equal weight for a shared model.
        banks = (owner,) if owner in BANKS else BANKS
        scores = []
        for bank in banks:
            features, labels = validation[bank]
            before = predict_scores(model, features)
            after = predict_scores(loaded, features)
            np.testing.assert_array_equal(before, after, err_msg=f"{name} on {bank}")
            scores.append(f1_score(labels, after >= recipe["threshold"]))

        validation_f1 = float(np.mean(scores))
        winner = pd.read_csv(RECORDS / f"{name}.csv").iloc[0]
        expected_f1 = winner[f"seed_{recipe['seed']}"]
        np.testing.assert_allclose(validation_f1, expected_f1, atol=1e-8, err_msg=name)
        restored[owner] = loaded
        settings[owner] = {**recipe, "validation_f1": validation_f1}
    return restored, settings


def score(labels, positive, scores, default_threshold: float = 0.5) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, positive, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(labels, positive),
        "precision": tp / max(1, tp + fp),
        "recall": tp / (tp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        f"f1_at_{default_threshold}": f1_score(labels, scores >= default_threshold),
    }


def evaluate_bank(bank: str, models: dict, settings: dict, predict_scores, default_threshold: float) -> list[dict]:
    """Compare the local model and all common models on the same test profiles."""
    features, labels = read_split(bank, "test")
    metadata = load_test_meta(bank)
    np.testing.assert_array_equal(income_labels(metadata), labels)

    predictions = {}
    rows = []
    for owner, model in models.items():
        if owner in BANKS and owner != bank:
            continue
        method = "local" if owner == bank else owner
        threshold = settings[owner]["threshold"]
        scores = predict_scores(model, features)
        if not np.isfinite(scores).all():
            raise ValueError(f"{bank} has non-finite scores for {method}.")
        predictions[method] = scores >= threshold
        rows.append({
            "bank": bank,
            "method": method,
            "test_rows": len(labels),
            "threshold": threshold,
            **score(labels, predictions[method], scores, default_threshold),
        })

    intervals = paired_intervals(labels, metadata.profile_hash, predictions)
    local_f1 = f1_score(labels, predictions["local"])
    for row in rows:
        row["lower_pp"], row["upper_pp"] = intervals[row["method"]]
        row["change_pp"] = 100 * (row["f1"] - local_f1)
    return rows


def evaluate(family: str, models: dict, histories: dict) -> tuple[pd.DataFrame, Path]:
    """Publish a dated run only after all checkpoints and scores are complete."""
    if family == "nn":
        from .networks import probabilities as predict_scores
    elif family == "xgb":
        from .boosting import probabilities as predict_scores
    elif family == "svm":
        from .svm import decision_scores as predict_scores
    else:
        raise ValueError(f"Unknown model family: {family}")

    # SVM scores are signed margins. The other models return probabilities.
    default_threshold = 0.0 if family == "svm" else 0.5
    started = datetime.now().astimezone()
    parent = ARTIFACT_DIR / "pilot" / family
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / started.strftime("%Y%m%d_%H%M%S_%f")

    with TemporaryDirectory(dir=parent) as temporary:
        run = Path(temporary) / "run"
        run.mkdir()
        restored, settings = verify_models(family, models, run, predict_scores)
        rows = []
        for bank in BANKS:
            rows.extend(evaluate_bank(bank, restored, settings, predict_scores, default_threshold))
        results = pd.DataFrame(rows)

        packages = ("flwr", "ray", "xgboost", "torch", "numpy", "scikit-learn")
        metadata = {
            "date": started.isoformat(),
            "feature_names": FEATURE_NAMES,
            "models": settings,
            "bootstrap": {"seed": 42, "draws": 1000, "unit": "test profile within bank"},
            "packages": {key: version(key) for key in packages},
        }
        if family == "svm":
            from practical.bank_data import NUMERIC
            from .svm import BANDS

            metadata["score_type"] = "signed margin"
            metadata["optional_bands"] = {
                name: {"width": width, "last_band_start": limit}
                for name, (width, limit) in zip(NUMERIC, BANDS, strict=True)
            }
        for name, history in histories.items():
            history.to_csv(run / f"{name}_rounds.csv", index=False)
        results.to_csv(run / "comparison.csv", index=False)
        (run / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        run.rename(folder)

    print(f"Verified {len(models)} saved models. Results in {folder}")
    return results, folder
