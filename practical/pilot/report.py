"""Score only the selected models. Save a reproducible snapshot of this run."""
from __future__ import annotations

import json
from datetime import datetime
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from practical.bank_data import ARTIFACT_DIR, FEATURE_NAMES, load_test_meta, labels as income_labels
from .uncertainty import paired_intervals
from .validation import BANKS, RECORDS, read_split, selected


def restore(model, family, recipe, path):
    if family == "nn":
        import torch
        from .networks import new_network

        torch.save(model.state_dict(), path)
        restored = new_network(recipe, recipe["seed"])
        restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return restored.eval()

    import xgboost as xgb

    model.save_model(path)
    restored = xgb.Booster()
    restored.load_model(path)
    restored.set_param({"nthread": 3})
    return restored


def score(labels, predictions, threshold: float) -> dict:
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite test scores")
    positive = predictions >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, positive, labels=[0, 1]).ravel()
    return {
        "test_rows": len(labels), "threshold": threshold, "f1": f1_score(labels, positive),
        "precision": tp / max(1, tp + fp), "recall": tp / (tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "f1_at_0.5": f1_score(labels, predictions >= 0.5),
    }


def evaluate(family: str, models: dict, histories: dict):
    """Check that the final fits reproduce validation before opening the test splits."""
    if family == "nn":
        from .networks import probabilities
    else:
        from .boosting import probabilities

    started = datetime.now().astimezone()
    folder = ARTIFACT_DIR / "pilot" / family / started.strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    for name, history in histories.items():
        history.to_csv(folder / f"{name}_rounds.csv", index=False)
    metadata = {
        "date": started.isoformat(), "feature_names": FEATURE_NAMES, "models": {},
        "bootstrap": {"seed": 42, "draws": 1000, "unit": "test profile within bank"},
        "packages": {key: version(key) for key in ("flwr", "ray", "xgboost", "torch", "numpy", "scikit-learn")},
    }
    restored = {}
    for owner, model in models.items():
        name = family + "_" + owner.replace(" ", "")
        recipe = selected(name)
        suffix = ".pt" if family == "nn" else ".ubj"
        loaded = restore(model, family, recipe, folder / (name + suffix))
        banks = (owner,) if owner in BANKS else BANKS
        scores = []
        for bank in banks:
            features, labels = read_split(bank, "validation")
            before = probabilities(model, features)
            after = probabilities(loaded, features)
            np.testing.assert_array_equal(before, after)
            scores.append(f1_score(labels, after >= recipe["threshold"]))
        expected = pd.read_csv(RECORDS / f"{name}.csv").iloc[0][f"seed_{recipe['seed']}"]
        np.testing.assert_allclose(np.mean(scores), expected, atol=1e-8, err_msg=name)
        metadata["models"][owner] = {**recipe, "validation_f1": float(np.mean(scores))}
        restored[owner] = loaded

    rows = []
    for bank in BANKS:
        features, labels = read_split(bank, "test")
        metadata_rows = load_test_meta(bank)
        np.testing.assert_array_equal(income_labels(metadata_rows), labels)
        predictions = {}
        bank_rows = []
        for owner, model in restored.items():
            if owner in BANKS and owner != bank:
                continue
            method = "local" if owner == bank else owner
            threshold = metadata["models"][owner]["threshold"]
            scores = probabilities(model, features)
            predictions[method] = scores >= threshold
            metrics = score(labels, scores, threshold)
            bank_rows.append({"bank": bank, "method": method, **metrics})
        intervals = paired_intervals(labels, metadata_rows.profile_hash, predictions)
        for row in bank_rows:
            row["lower_pp"], row["upper_pp"] = intervals[row["method"]]
            rows.append(row)
    results = pd.DataFrame(rows)
    local_f1 = results.loc[results.method == "local"].set_index("bank").f1
    results["change_pp"] = 100 * (results.f1 - results.bank.map(local_f1))
    results.to_csv(folder / "comparison.csv", index=False)
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Verified {len(models)} saved models. Results in {folder}")
    return results, folder
