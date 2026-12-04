import base64
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord, Message, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation

from federated_model import BinaryMLP, get_parameters, predict_proba, set_parameters, train_local
from federated_tree import (
    GradientBoostingClient,
    local_probability_ensemble,
    merge_tree_models,
    normalize_gbm_grid,
    normalize_gbm_params,
)

BASE_DIR = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG = {
    "NUM_CLIENTS": 5,
    "WEIGHTS": [0.2, 0.2, 0.2, 0.2, 0.2],
    "SEED": 42,
    "NUM_ROUNDS": 10,
    "FEDERATION_MODE": "gbm_tree_merge",
    "TRAIN_DATA": None,
    "TEST_DATA": None,
    "CLIENT_DATA": None,
    "POSITIVE_WEIGHTS": None,
    "MLP_HIDDEN_SIZES": [64, 32],
    "MLP_DROPOUT": 0.2,
    "LOCAL_EPOCHS": 1,
    "BATCH_SIZE": 256,
    "LEARNING_RATE": 0.001,
    "THRESHOLD": 0.5,
    "GBM_PARAMS": {
        "learning_rate": 0.1,
        "n_estimators": 100,
        "max_depth": 3,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "subsample": 0.8,
        "ccp_alpha": 0.0,
    },
    "GBM_PARAM_GRID": {
        "learning_rate": [0.05, 0.1],
        "n_estimators": [50, 100],
        "max_depth": [2, 3],
        "min_samples_leaf": [20, 40],
    },
    "GBM_OPTIMIZED": False,
    "GBM_THRESHOLD": 0.42,
    "CLIENT_PARAMS": None,
    "CLIENT_OPTIMIZED": None,
    "CLIENT_USE_SERVER_PARAMS": None,
}

AUTO_TEST_SIZE = 0.2
COLUMN_ALIASES = {"educational-num": "education-num", "gender": "sex"}
DROP_COLUMNS = ("fnlwgt", "education", "institute")


def normalize_client_map(value, name):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return {str(key): item for key, item in value.items()}


def normalize_bool_map(value, name):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return {str(key): bool(item) for key, item in value.items()}


def normalize_config(config=None):
    merged = {key: value for key, value in DEFAULT_CONFIG.items()}
    for key, value in (config or {}).items():
        if key in merged:
            merged[key] = value
    merged["NUM_CLIENTS"] = int(merged["NUM_CLIENTS"])
    merged["SEED"] = int(merged["SEED"])
    merged["NUM_ROUNDS"] = int(merged["NUM_ROUNDS"])
    merged["MLP_DROPOUT"] = float(merged["MLP_DROPOUT"])
    merged["LOCAL_EPOCHS"] = int(merged["LOCAL_EPOCHS"])
    merged["BATCH_SIZE"] = int(merged["BATCH_SIZE"])
    merged["LEARNING_RATE"] = float(merged["LEARNING_RATE"])
    merged["THRESHOLD"] = float(merged["THRESHOLD"])
    merged["GBM_THRESHOLD"] = float(merged["GBM_THRESHOLD"])
    merged["GBM_OPTIMIZED"] = bool(merged["GBM_OPTIMIZED"])
    if merged["FEDERATION_MODE"] not in {"mlp_fedavg", "gbm_tree_merge"}:
        raise ValueError("FEDERATION_MODE must be mlp_fedavg or gbm_tree_merge")
    merged["GBM_PARAMS"] = normalize_gbm_params(merged["GBM_PARAMS"])
    merged["GBM_PARAM_GRID"] = normalize_gbm_grid(merged["GBM_PARAM_GRID"])
    train_data = merged["TRAIN_DATA"]
    if train_data is not None:
        if not isinstance(train_data, str):
            raise ValueError("TRAIN_DATA must be a file path or null")
        merged["TRAIN_DATA"] = train_data.strip() or None
    test_data = merged["TEST_DATA"]
    if test_data is not None:
        if not isinstance(test_data, str):
            raise ValueError("TEST_DATA must be a file path or null")
        merged["TEST_DATA"] = test_data.strip() or None
    client_data = normalize_client_map(merged["CLIENT_DATA"], "CLIENT_DATA")
    for key, value in client_data.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"CLIENT_DATA[{key}] must be a non-empty file path")
        client_data[key] = value.strip()
    merged["CLIENT_DATA"] = client_data or None
    client_params = normalize_client_map(merged["CLIENT_PARAMS"], "CLIENT_PARAMS")
    merged["CLIENT_PARAMS"] = {
        key: normalize_gbm_params(value, f"CLIENT_PARAMS[{key}]") for key, value in client_params.items()
    }
    merged["CLIENT_OPTIMIZED"] = normalize_bool_map(merged["CLIENT_OPTIMIZED"], "CLIENT_OPTIMIZED")
    merged["CLIENT_USE_SERVER_PARAMS"] = normalize_bool_map(
        merged["CLIENT_USE_SERVER_PARAMS"], "CLIENT_USE_SERVER_PARAMS"
    )
    hidden = merged["MLP_HIDDEN_SIZES"]
    if isinstance(hidden, str):
        hidden = [part for part in hidden.split(",") if part.strip()]
    merged["MLP_HIDDEN_SIZES"] = [int(size) for size in hidden]
    positive_weights = merged["POSITIVE_WEIGHTS"]
    if positive_weights is not None:
        positive_weights = [float(value) for value in positive_weights]
        if any(value < 0 for value in positive_weights) or sum(positive_weights) <= 0:
            raise ValueError("POSITIVE_WEIGHTS must be non-negative and sum to a positive number")
        merged["POSITIVE_WEIGHTS"] = positive_weights
    if merged["NUM_CLIENTS"] < 1:
        raise ValueError("NUM_CLIENTS must be at least 1")
    if merged["NUM_ROUNDS"] < 1:
        raise ValueError("NUM_ROUNDS must be at least 1")
    if merged["LOCAL_EPOCHS"] < 1:
        raise ValueError("LOCAL_EPOCHS must be at least 1")
    if merged["BATCH_SIZE"] < 1:
        raise ValueError("BATCH_SIZE must be at least 1")
    if merged["LEARNING_RATE"] <= 0:
        raise ValueError("LEARNING_RATE must be positive")
    if not 0 <= merged["MLP_DROPOUT"] < 1:
        raise ValueError("MLP_DROPOUT must be in [0, 1)")
    if not 0 <= merged["THRESHOLD"] <= 1:
        raise ValueError("THRESHOLD must be in [0, 1]")
    if any(size < 1 for size in merged["MLP_HIDDEN_SIZES"]):
        raise ValueError("MLP_HIDDEN_SIZES must contain positive integers")
    return merged


def resolve_data_path(value):
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


def load_csv(value):
    path = resolve_data_path(value)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    frame = pd.read_csv(path)
    frame = frame.rename(columns={key: name for key, name in COLUMN_ALIASES.items() if key in frame.columns})
    for column in frame.select_dtypes(exclude="number").columns:
        frame[column] = frame[column].str.strip().replace({"?": np.nan, "*": np.nan, "": np.nan})
    frame["income"] = frame["income"].str.rstrip(".").eq(">50K").astype(int)
    return frame


def engineer(frame):
    frame = frame.drop(columns=[column for column in DROP_COLUMNS if column in frame.columns]).copy()
    frame["has_capital_gain"] = frame["capital-gain"].gt(0).astype(int)
    frame["has_capital_loss"] = frame["capital-loss"].gt(0).astype(int)
    return frame


def encode_frames(train, test):
    numeric = train.select_dtypes(include="number").columns.drop("income").tolist()
    categorical = [column for column in train.columns if column not in numeric + ["income"]]
    preprocessor = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("numeric", Pipeline([("scale", StandardScaler())]), numeric),
        ]
    )
    X = preprocessor.fit_transform(train.drop(columns="income")).astype(np.float32)
    y = train["income"].to_numpy()
    X_test = preprocessor.transform(test.drop(columns="income")).astype(np.float32)
    y_test = test["income"].to_numpy()
    return preprocessor, X, y, X_test, y_test


def prepare_data(config, active_client_ids=None):
    if active_client_ids is None:
        active_client_ids = list(range(config["NUM_CLIENTS"]))
    client_data = config["CLIENT_DATA"]
    if not client_data:
        if not config["TRAIN_DATA"]:
            raise ValueError("TRAIN_DATA is required unless every active client has its own data file")
        train = engineer(load_csv(config["TRAIN_DATA"]))
        if config["TEST_DATA"]:
            test = engineer(load_csv(config["TEST_DATA"]))
        else:
            train, test = train_test_split(
                train,
                test_size=AUTO_TEST_SIZE,
                random_state=config["SEED"],
                stratify=train["income"],
            )
        _, X, y, X_test, y_test = encode_frames(train, test)
        return None, X, y, X_test, y_test

    missing = [client_id for client_id in active_client_ids if str(client_id) not in client_data]
    if missing:
        raise ValueError(f"CLIENT_DATA is missing for active clients: {missing}")
    paths = {client_id: client_data[str(client_id)] for client_id in active_client_ids}
    unique_paths = list(dict.fromkeys(paths.values()))

    train_frames = {}
    test_frames = []
    for path in unique_paths:
        frame = engineer(load_csv(path))
        split_train, split_test = train_test_split(
            frame,
            test_size=AUTO_TEST_SIZE,
            random_state=config["SEED"],
            stratify=frame["income"],
        )
        train_frames[path] = split_train
        test_frames.append(split_test)
    test = pd.concat(test_frames, ignore_index=True)

    pooled = pd.concat([train_frames[path] for path in paths.values()], ignore_index=True)
    preprocessor, X, y, X_test, y_test = encode_frames(pooled, test)
    encoded = {
        path: (
            preprocessor.transform(frame.drop(columns="income")).astype(np.float32),
            frame["income"].to_numpy(),
        )
        for path, frame in train_frames.items()
    }
    partitions = [encoded[paths[client_id]] for client_id in active_client_ids]
    return partitions, X, y, X_test, y_test


def client_sizes(n, num_clients, weights, seed):
    rng = np.random.default_rng(seed)
    if weights is None:
        weights = rng.uniform(0.5, 1.5, size=num_clients)
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (num_clients,):
            raise ValueError(f"WEIGHTS must have {num_clients} entries or be null")
        if np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("WEIGHTS must be non-negative and sum to a positive number")
    sizes = np.floor(weights / weights.sum() * n).astype(int)
    if np.any(sizes < 1):
        raise ValueError("WEIGHTS is too skewed: every client needs at least one row")
    sizes[-1] += n - sizes.sum()
    return sizes, weights


def make_partitions(X_data, y_data, num_clients, weights, seed):
    sizes, used_weights = client_sizes(len(X_data), num_clients, weights, seed)
    order = np.random.default_rng(seed).permutation(len(X_data))
    indices = np.split(order, np.cumsum(sizes)[:-1])
    return [(X_data[idx], y_data[idx]) for idx in indices], sizes, used_weights


def make_label_skew_partitions(X_data, y_data, num_clients, size_weights, positive_weights, seed):
    """Partition rows so clients also differ in their positive-label share."""
    positive_weights = np.asarray(positive_weights, dtype=float)
    if positive_weights.shape != (num_clients,) or not np.isfinite(positive_weights).all():
        raise ValueError(f"POSITIVE_WEIGHTS must contain {num_clients} finite values")
    if np.any(positive_weights < 0) or positive_weights.sum() <= 0:
        raise ValueError("POSITIVE_WEIGHTS must be non-negative and sum to a positive number")
    if set(np.unique(y_data)) != {0, 1}:
        raise ValueError("Label skew expects binary labels 0 and 1")

    sizes, used_weights = client_sizes(len(y_data), num_clients, size_weights, seed)
    positive_counts = np.floor(positive_weights / positive_weights.sum() * np.count_nonzero(y_data == 1)).astype(int)
    positive_counts[-1] += np.count_nonzero(y_data == 1) - positive_counts.sum()
    negative_counts = sizes - positive_counts
    if np.any(positive_counts < 1) or np.any(negative_counts < 1):
        raise ValueError("Label skew is too strong: every client needs both classes")

    rng = np.random.default_rng(seed)
    positive_indices = rng.permutation(np.flatnonzero(y_data == 1))
    negative_indices = rng.permutation(np.flatnonzero(y_data == 0))
    positive_parts = np.split(positive_indices, np.cumsum(positive_counts)[:-1])
    negative_parts = np.split(negative_indices, np.cumsum(negative_counts)[:-1])
    indices = [
        rng.permutation(np.concatenate((positive, negative)))
        for positive, negative in zip(positive_parts, negative_parts)
    ]
    assigned = np.concatenate(indices)
    assert len(assigned) == len(y_data) and len(np.unique(assigned)) == len(y_data)
    return [(X_data[index], y_data[index]) for index in indices], sizes, used_weights


class FederatedMLPClient:
    """A client that trains model parameters locally and returns them."""

    def __init__(self, client_id, X_data, y_data, config):
        self.client_id = client_id
        self.X_data = X_data
        self.y_data = y_data
        self.seed = int(config["SEED"])
        self.local_epochs = int(config["LOCAL_EPOCHS"])
        self.batch_size = int(config["BATCH_SIZE"])
        self.learning_rate = float(config["LEARNING_RATE"])
        self.model = BinaryMLP(
            input_dim=int(X_data.shape[1]),
            hidden_sizes=config["MLP_HIDDEN_SIZES"],
            dropout=float(config["MLP_DROPOUT"]),
        )
        self.round = 0

    @property
    def num_examples(self):
        return len(self.y_data)

    @property
    def class_counts(self):
        return np.array([np.count_nonzero(self.y_data == label) for label in (0, 1)])

    def fit(self, parameters):
        set_parameters(self.model, parameters)
        self.round += 1
        train_local(
            self.model,
            self.X_data,
            self.y_data,
            epochs=self.local_epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            seed=self.seed + self.round,
        )
        return get_parameters(self.model)


def metrics_from_probs(probs, y_true, threshold):
    predicted = (probs >= threshold).astype(int)
    if np.unique(probs).size < 2:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "roc_auc": 0.5,
        }
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
    }


def build_apps(clients, initial_model, X_test, y_test, threshold, num_rounds, history, aggregated, unweighted):
    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context):
        pid = context.node_config["partition-id"]
        client = clients[pid]
        parameters = msg.content["arrays"].to_numpy_ndarrays()
        updated = client.fit(parameters)
        content = RecordDict(
            {
                "arrays": ArrayRecord(numpy_ndarrays=updated),
                "metrics": MetricRecord({"num-examples": client.num_examples}),
            }
        )
        return Message(content=content, reply_to=msg)

    server_app = ServerApp()
    global_model = initial_model

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
            parameters = arrays.to_numpy_ndarrays()
            set_parameters(global_model, parameters)
            probs = predict_proba(global_model, X_test)
            metrics = metrics_from_probs(probs, y_test, threshold)
            if server_round > 0:
                history.append({"round": server_round, **metrics})
                aggregated.append(parameters)
            return MetricRecord(metrics)

        class CompareFedAvg(FedAvg):
            def aggregate_train(self, server_round, replies):
                replies = list(replies)
                arrays, metrics = super().aggregate_train(server_round, replies)
                valid = [
                    reply.content["arrays"].to_numpy_ndarrays()
                    for reply in replies
                    if not reply.has_error()
                ]
                if valid:
                    unweighted.append(
                        [np.mean([client_params[index] for client_params in valid], axis=0) for index in range(len(valid[0]))]
                    )
                return arrays, metrics

        strategy = CompareFedAvg(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=1, min_available_nodes=1)
        strategy.start(
            grid=grid,
            initial_arrays=ArrayRecord(numpy_ndarrays=get_parameters(initial_model)),
            train_config=ConfigRecord({}),
            num_rounds=num_rounds,
            evaluate_fn=evaluate_fn,
        )

    return client_app, server_app


def run_federation(clients, initial_model, X_test, y_test, threshold, num_rounds):
    history = []
    aggregated = []
    unweighted = []
    client_app, server_app = build_apps(
        clients,
        initial_model,
        X_test,
        y_test,
        threshold,
        num_rounds,
        history,
        aggregated,
        unweighted,
    )
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=len(clients),
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )
    return history, aggregated, unweighted


def figure_to_data_uri(figure):
    buffer = BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(figure)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def class_distribution_chart(client_rows):
    sns.set_theme(style="whitegrid")
    colors = sns.color_palette("deep", 2)
    frame = pd.DataFrame(client_rows)
    figure, ax = plt.subplots(figsize=(9, 4))
    bottom = np.zeros(len(frame))
    for label, column, color in ((0, "<=50K", colors[0]), (1, ">50K", colors[1])):
        ax.bar(frame["client"], frame[column], bottom=bottom, color=color, label=column)
        bottom += frame[column].to_numpy()
    ax.set(xlabel="client ID", ylabel="# samples", title="Income class distribution by client")
    ax.set_xticks(frame["client"])
    ax.legend(title="income")
    figure.tight_layout()
    return figure_to_data_uri(figure)


def client_sizes_chart(client_rows):
    sns.set_theme(style="whitegrid")
    frame = pd.DataFrame(client_rows)
    figure, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=frame, x="client", y="rows", hue="client", palette="viridis", legend=False, ax=ax)
    ax.set(xlabel="client ID", ylabel="# samples", title="Client sample counts")
    figure.tight_layout()
    return figure_to_data_uri(figure)


def history_chart(history):
    sns.set_theme(style="whitegrid")
    frame = pd.DataFrame(history)
    if frame.empty:
        return None
    frame = frame.melt(id_vars="round", var_name="metric", value_name="value")
    figure, ax = plt.subplots(figsize=(9, 4))
    sns.lineplot(data=frame, x="round", y="value", hue="metric", marker="o", ax=ax)
    ax.set(xlabel="round", ylabel="score", title="Federated metrics by round")
    ax.legend(title="metric")
    figure.tight_layout()
    return figure_to_data_uri(figure)


def comparison_chart(comparison):
    sns.set_theme(style="whitegrid")
    frame = pd.DataFrame(comparison).reset_index(names="model").melt(id_vars="model", var_name="metric", value_name="value")
    figure, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=frame, x="metric", y="value", hue="model", ax=ax)
    ax.set(xlabel="metric", ylabel="score", title="Central vs federated")
    ax.legend(title="model")
    figure.tight_layout()
    return figure_to_data_uri(figure)


def model_from_parameters(parameters, input_dim, config):
    model = BinaryMLP(
        input_dim=input_dim,
        hidden_sizes=config["MLP_HIDDEN_SIZES"],
        dropout=float(config["MLP_DROPOUT"]),
    )
    set_parameters(model, parameters)
    return model


def fit_central_gbm(X, y, config):
    """Fit the central GBM baseline, optionally tuning it with grid search."""
    estimator = GradientBoostingClassifier(random_state=config["SEED"], **config["GBM_PARAMS"])
    if not config["GBM_OPTIMIZED"]:
        return estimator.fit(X, y), None
    search = GridSearchCV(
        estimator,
        param_grid=config["GBM_PARAM_GRID"],
        scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=config["SEED"]),
        n_jobs=1,
        refit=True,
    )
    search.fit(X, y)
    return search.best_estimator_, {
        "best_params": dict(search.best_params_),
        "best_score": float(search.best_score_),
    }


def run_gbm_tree_merge(cfg, active_client_ids, partitions, X_test, progress):
    clients = []
    for index, client_id in enumerate(active_client_ids):
        key = str(client_id)
        use_server_params = cfg["CLIENT_USE_SERVER_PARAMS"].get(key, True)
        local_params = cfg["CLIENT_PARAMS"].get(key, cfg["GBM_PARAMS"])
        if not use_server_params and key not in cfg["CLIENT_PARAMS"]:
            raise ValueError(f"CLIENT_PARAMS is missing for client {client_id}")
        clients.append(
            GradientBoostingClient(
                client_id,
                partitions[index][0],
                partitions[index][1],
                local_params,
                cfg["GBM_PARAMS"],
                use_server_params,
                cfg["CLIENT_OPTIMIZED"].get(key, False),
                cfg["GBM_PARAM_GRID"],
                cfg["SEED"],
            )
        )
    if progress:
        progress({"stage": "training", "message": f"Training {len(clients)} local GBM(s)"})
    for client in clients:
        client.fit()
    weights = [client.num_examples for client in clients]
    merged = merge_tree_models(clients, weights)
    simple_merged = merge_tree_models(clients, [1.0] * len(clients))
    ensemble_probs = local_probability_ensemble(clients, weights, X_test)
    return clients, merged, simple_merged, ensemble_probs


def run_experiment(config=None, active_client_ids=None, progress=None):
    cfg = normalize_config(config)
    if active_client_ids is None:
        active_client_ids = list(range(cfg["NUM_CLIENTS"]))
    active_client_ids = sorted(int(client_id) for client_id in active_client_ids)
    if not active_client_ids:
        raise ValueError("Connect at least one client to the server")
    if len(set(active_client_ids)) != len(active_client_ids):
        raise ValueError("connected client IDs must be unique")
    if any(client_id < 0 or client_id >= cfg["NUM_CLIENTS"] for client_id in active_client_ids):
        raise ValueError("connected client IDs are outside the configured client range")

    if progress:
        progress({"stage": "preparing", "message": "Loading and preprocessing dataset"})
    partitions, X, y, X_test, y_test = prepare_data(cfg, active_client_ids)
    input_dim = int(X.shape[1])
    if partitions is not None:
        sizes = np.array([len(partition[1]) for partition in partitions])
        used_weights = sizes / sizes.sum()
    else:
        weights = cfg["WEIGHTS"]
        if isinstance(weights, dict):
            weights = [weights.get(str(client_id), weights.get(client_id)) for client_id in active_client_ids]
            if any(value is None for value in weights):
                raise ValueError("WEIGHTS is missing an active client")
        if cfg["POSITIVE_WEIGHTS"] is not None:
            if len(cfg["POSITIVE_WEIGHTS"]) != len(active_client_ids):
                raise ValueError("POSITIVE_WEIGHTS must have one entry per active client")
            partitions, sizes, used_weights = make_label_skew_partitions(
                X,
                y,
                len(active_client_ids),
                weights,
                cfg["POSITIVE_WEIGHTS"],
                cfg["SEED"],
            )
        else:
            partitions, sizes, used_weights = make_partitions(X, y, len(active_client_ids), weights, cfg["SEED"])
    if cfg["FEDERATION_MODE"] == "gbm_tree_merge":
        clients, merged, simple_merged, ensemble_probs = run_gbm_tree_merge(
            cfg, active_client_ids, partitions, X_test, progress
        )
        history = []
        tree_merge = {"enabled": True, "num_trees": len(merged.trees)}
    else:
        clients = [
            FederatedMLPClient(
                client_id,
                partitions[index][0],
                partitions[index][1],
                cfg,
            )
            for index, client_id in enumerate(active_client_ids)
        ]

        if progress:
            progress(
                {"stage": "training", "message": f"Federating {len(clients)} client(s) for {cfg['NUM_ROUNDS']} round(s)"}
            )
        torch.manual_seed(cfg["SEED"])
        initial_model = BinaryMLP(input_dim, cfg["MLP_HIDDEN_SIZES"], cfg["MLP_DROPOUT"])
        history, aggregated, unweighted = run_federation(
            clients,
            initial_model,
            X_test,
            y_test,
            cfg["THRESHOLD"],
            cfg["NUM_ROUNDS"],
        )
        tree_merge = {"enabled": False, "num_trees": 0}

    if progress:
        progress({"stage": "evaluating", "message": "Building central baselines and report"})
    central_gbm, gbm_search = fit_central_gbm(X, y, cfg)
    central_gbm_probs = central_gbm.predict_proba(X_test)[:, 1]

    if cfg["FEDERATION_MODE"] == "gbm_tree_merge":
        merged_probs = merged.predict_proba(X_test)[:, 1]
        simple_probs = simple_merged.predict_proba(X_test)[:, 1]
        comparison = {
            "Central GBM": metrics_from_probs(central_gbm_probs, y_test, cfg["GBM_THRESHOLD"]),
            "FedTree merged GBM weighted": metrics_from_probs(merged_probs, y_test, cfg["GBM_THRESHOLD"]),
            "FedTree merged GBM simple": metrics_from_probs(simple_probs, y_test, cfg["GBM_THRESHOLD"]),
            "Local GBM probability ensemble": metrics_from_probs(ensemble_probs, y_test, cfg["GBM_THRESHOLD"]),
        }
    else:
        torch.manual_seed(cfg["SEED"])
        central_mlp = BinaryMLP(input_dim, cfg["MLP_HIDDEN_SIZES"], cfg["MLP_DROPOUT"])
        train_local(
            central_mlp,
            X,
            y,
            epochs=cfg["LOCAL_EPOCHS"] * cfg["NUM_ROUNDS"],
            batch_size=cfg["BATCH_SIZE"],
            learning_rate=cfg["LEARNING_RATE"],
            seed=cfg["SEED"],
        )
        central_mlp_probs = predict_proba(central_mlp, X_test)

        federated_weighted_probs = predict_proba(model_from_parameters(aggregated[-1], input_dim, cfg), X_test)
        federated_simple_probs = (
            predict_proba(model_from_parameters(unweighted[-1], input_dim, cfg), X_test)
            if unweighted
            else federated_weighted_probs
        )

        comparison = {
            "Central GBM": metrics_from_probs(central_gbm_probs, y_test, cfg["GBM_THRESHOLD"]),
            "Central MLP": metrics_from_probs(central_mlp_probs, y_test, cfg["THRESHOLD"]),
            "Federated MLP weighted": metrics_from_probs(federated_weighted_probs, y_test, cfg["THRESHOLD"]),
            "Federated MLP simple": metrics_from_probs(federated_simple_probs, y_test, cfg["THRESHOLD"]),
        }

    client_rows = []
    active_rows = sum(client.num_examples for client in clients)
    for client in clients:
        counts = client.class_counts
        row = {
            "client": client.client_id,
            "rows": int(client.num_examples),
            "share": float(client.num_examples / len(y)),
            "simple_weight": 1 / len(active_client_ids) if client.client_id in active_client_ids else 0.0,
            "weighted_weight": client.num_examples / active_rows if client.client_id in active_client_ids else 0.0,
            "<=50K": int(counts[0]),
            ">50K": int(counts[1]),
            "connected": client.client_id in active_client_ids,
        }
        if cfg["FEDERATION_MODE"] == "gbm_tree_merge":
            row.update(
                {
                    "params_source": "server" if client.use_server_params else "local",
                    "optimized": client.optimized,
                    "best_params": client.best_params,
                    "best_score": client.best_score,
                }
            )
        client_rows.append(row)

    return {
        "config": cfg,
        "weights": used_weights.tolist(),
        "clients": client_rows,
        "history": history,
        "comparison": comparison,
        "gbm_search": {
            "optimized": cfg["GBM_OPTIMIZED"],
            "best_params": (gbm_search or {}).get("best_params"),
            "best_score": (gbm_search or {}).get("best_score"),
        },
        "tree_merge": tree_merge,
        "charts": {
            "class_distribution": class_distribution_chart(client_rows),
            "client_sizes": client_sizes_chart(client_rows),
            "history": history_chart(history),
            "comparison": comparison_chart(comparison),
        },
    }
