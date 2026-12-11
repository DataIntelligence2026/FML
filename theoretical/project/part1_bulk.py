"""Run the Part 1 MLP comparisons in one process with the app's client code."""

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
import sys
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from federated_core import (
    DEFAULT_CONFIG,
    FederatedMLPClient,
    make_label_skew_partitions,
    make_partitions,
    metrics_from_probs,
    model_from_parameters,
    prepare_data,
    resolve_data_path,
)
from federated_model import BinaryMLP, get_parameters, predict_proba, train_local


PROFILES = {
    "iid": (False, False),
    "size_only": (True, False),
    "label_only": (False, True),
    "size_and_label": (True, True),
}


def make_split(X, y, count, profile, seed):
    uneven, skew = PROFILES[profile]
    sizes = np.linspace(1, 3, count) if uneven else np.ones(count)
    if skew:
        positive = sizes * np.linspace(0.55, 1.65, count)
        partitions, _, _ = make_label_skew_partitions(X, y, count, sizes, positive, seed)
    else:
        partitions, _, _ = make_partitions(X, y, count, sizes, seed)
    return partitions


def scores(model, X_test, y_test, cfg):
    return metrics_from_probs(predict_proba(model, X_test), y_test, cfg["THRESHOLD"])


def mean_parameters(updates, weights=None):
    return [np.average(layer, weights=weights, axis=0).astype(np.float32) for layer in zip(*updates)]


def fit_federated(partitions, initial, X_test, y_test, cfg, weighted):
    clients = [FederatedMLPClient(i, X, y, cfg) for i, (X, y) in enumerate(partitions)]
    row_counts = [client.num_examples for client in clients]
    params = get_parameters(initial)
    for _ in range(cfg["NUM_ROUNDS"]):
        updates = [client.fit(params) for client in clients]
        params = mean_parameters(updates, row_counts if weighted else None)
    final = model_from_parameters(params, X_test.shape[1], cfg)
    metrics = scores(final, X_test, y_test, cfg)
    if weighted:
        final_equal = model_from_parameters(mean_parameters(updates), X_test.shape[1], cfg)
        return metrics, scores(final_equal, X_test, y_test, cfg)
    return metrics, None


def fit_baseline(initial, X, y, X_test, y_test, cfg):
    model = deepcopy(initial)
    train_local(
        model, X, y,
        epochs=cfg["NUM_ROUNDS"] * cfg["LOCAL_EPOCHS"],
        batch_size=cfg["BATCH_SIZE"],
        learning_rate=cfg["LEARNING_RATE"],
        seed=cfg["SEED"],
    )
    return scores(model, X_test, y_test, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    repo = Path(__file__).resolve().parents[2]
    X, y, X_test, y_test = prepare_data(DEFAULT_CONFIG)
    rows = []
    for seed, epochs in itertools.product((42, 43, 44), (1, 2)):
        cfg = {**DEFAULT_CONFIG, "SEED": seed, "LOCAL_EPOCHS": epochs}
        torch.manual_seed(seed)
        initial = BinaryMLP(X.shape[1], cfg["MLP_HIDDEN_SIZES"], cfg["MLP_DROPOUT"])
        central = fit_baseline(initial, X, y, X_test, y_test, cfg)
        for count, profile in itertools.product((3, 5, 10), PROFILES):
            parts = make_split(X, y, count, profile, seed)
            local = [fit_baseline(initial, x, labels, X_test, y_test, cfg) for x, labels in parts]
            weighted, last_equal = fit_federated(parts, initial, X_test, y_test, cfg, weighted=True)
            equal, _ = fit_federated(parts, initial, X_test, y_test, cfg, weighted=False)
            rows.append({
                "seed": seed, "clients": count, "local_epochs": epochs, "profile": profile,
                "partitions": [{"rows": len(labels), "positive_rows": int(labels.sum())} for _, labels in parts],
                "central_mlp": central,
                "local_mlp_each": local,
                "local_mlp_mean": {key: float(np.mean([m[key] for m in local])) for key in local[0]},
                "fed_weighted": weighted, "fed_equal": equal, "fed_last_equal": last_equal,
            })
        print(f"Completed seed {seed}, {epochs} local epoch(s): {len(rows)} settings", flush=True)

    result = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "numpy", "pandas", "scikit-learn")},
        "data": {name: hashlib.sha256((resolve_data_path(DEFAULT_CONFIG["DATA"]) / name).read_bytes()).hexdigest()
                 for name in ("train.csv", "test.csv")},
        "train_rows": len(y), "test_rows": len(y_test), "features": X.shape[1],
        "train_positive_rows": int(y.sum()), "test_positive_rows": int(y_test.sum()),
        "config": {key: DEFAULT_CONFIG[key] for key in ("NUM_ROUNDS", "MLP_HIDDEN_SIZES", "MLP_DROPOUT",
                                                        "BATCH_SIZE", "LEARNING_RATE", "THRESHOLD")},
        "runs": rows,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
