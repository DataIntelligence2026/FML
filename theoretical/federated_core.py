import base64
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord, Message, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_CONFIG = {
    "NUM_CLIENTS": 5,
    "WEIGHTS": [0.2, 0.2, 0.2, 0.2, 0.2],
    "SEED": 42,
    "NUM_ROUNDS": 1,
    "OPTIMIZED": True,
    "DATA": "project/dataset",
    "GBM_PARAMS": {
        "learning_rate": 0.05,
        "max_iter": 400,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 40,
        "l2_regularization": 10.0,
    },
    "GBM_PARAM_GRID": {
        "learning_rate": [0.05, 0.1],
        "max_iter": [200, 400],
        "max_leaf_nodes": [15, 31],
        "min_samples_leaf": [20, 40],
        "l2_regularization": [0.0, 10.0],
    },
    "GBM_THRESHOLD": 0.42,
    "CLIENT_PARAMS": None,
    "CLIENT_OPTIMIZED": None,
}


def normalize_config(config=None):
    merged = {key: value for key, value in DEFAULT_CONFIG.items()}
    for key, value in (config or {}).items():
        if key in merged:
            merged[key] = value
    merged["NUM_CLIENTS"] = int(merged["NUM_CLIENTS"])
    merged["SEED"] = int(merged["SEED"])
    merged["NUM_ROUNDS"] = int(merged["NUM_ROUNDS"])
    merged["GBM_THRESHOLD"] = float(merged["GBM_THRESHOLD"])
    merged["OPTIMIZED"] = bool(merged["OPTIMIZED"])
    if merged["NUM_CLIENTS"] < 1:
        raise ValueError("NUM_CLIENTS must be at least 1")
    if merged["NUM_ROUNDS"] < 1:
        raise ValueError("NUM_ROUNDS must be at least 1")
    return merged


def resolve_data_path(value):
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


def load(filename, data_dir):
    frame = pd.read_csv(resolve_data_path(data_dir) / filename)
    for column in frame.select_dtypes(exclude="number").columns:
        frame[column] = frame[column].str.strip()
    frame["income"] = frame["income"].eq(">50K").astype(int)
    return frame


def engineer(frame):
    frame = frame.drop(columns=["fnlwgt", "education"]).copy()
    frame["has_capital_gain"] = frame["capital-gain"].gt(0).astype(int)
    frame["has_capital_loss"] = frame["capital-loss"].gt(0).astype(int)
    return frame


def prepare_data(config):
    train = engineer(load("train.csv", config["DATA"]))
    test = engineer(load("test.csv", config["DATA"]))
    numeric = train.select_dtypes(include="number").columns.drop("income").tolist()
    categorical = [column for column in train.columns if column not in numeric + ["income"]]
    preprocessor = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("numeric", "passthrough", numeric),
        ]
    )
    X = preprocessor.fit_transform(train.drop(columns="income")).astype(np.float32)
    y = train["income"].to_numpy()
    X_test = preprocessor.transform(test.drop(columns="income")).astype(np.float32)
    y_test = test["income"].to_numpy()
    return X, y, X_test, y_test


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


class GradientBoostingClient:
    def __init__(self, client_id, X_data, y_data, hyperparameters, seed, optimized=False, param_grid=None):
        self.client_id = client_id
        self.X_data = X_data
        self.y_data = y_data
        self.hyperparameters = hyperparameters
        self.seed = seed
        self.optimized = optimized
        self.param_grid = param_grid or DEFAULT_CONFIG["GBM_PARAM_GRID"]
        self.model = None
        self.best_params_ = None
        self.best_score_ = None

    @property
    def num_examples(self):
        return len(self.y_data)

    @property
    def class_counts(self):
        return np.array([np.count_nonzero(self.y_data == label) for label in (0, 1)])

    def fit(self):
        if self.optimized:
            search = GridSearchCV(
                HistGradientBoostingClassifier(random_state=self.seed),
                param_grid=self.param_grid,
                scoring="f1",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed),
                n_jobs=1,
                refit=True,
            )
            search.fit(self.X_data, self.y_data)
            self.model = search.best_estimator_
            self.best_params_ = search.best_params_
            self.best_score_ = search.best_score_
        else:
            self.model = HistGradientBoostingClassifier(random_state=self.seed, **self.hyperparameters)
            self.model.fit(self.X_data, self.y_data)
            self.best_params_ = dict(self.hyperparameters)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X).astype(np.float32)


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


def build_apps(clients, X_test, y_test, threshold, num_rounds, history, aggregated, unweighted):
    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context):
        pid = context.node_config["partition-id"]
        client = clients[pid]
        client.fit()
        probs = client.predict_proba(X_test)[:, 1]
        content = RecordDict(
            {
                "arrays": ArrayRecord(numpy_ndarrays=[probs]),
                "metrics": MetricRecord({"num-examples": client.num_examples}),
            }
        )
        return Message(content=content, reply_to=msg)

    server_app = ServerApp()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
            probs = arrays["0"].numpy()
            metrics = metrics_from_probs(probs, y_test, threshold)
            history.append({"round": server_round, **metrics})
            aggregated.append(probs.copy())
            return MetricRecord(metrics)

        class CompareFedAvg(FedAvg):
            def aggregate_train(self, server_round, replies):
                replies = list(replies)
                arrays, metrics = super().aggregate_train(server_round, replies)
                valid = [reply.content["arrays"]["0"].numpy() for reply in replies if not reply.has_error()]
                if valid:
                    unweighted.append(np.mean(valid, axis=0))
                return arrays, metrics

        strategy = CompareFedAvg(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=1, min_available_nodes=1)
        strategy.start(
            grid=grid,
            initial_arrays=ArrayRecord(numpy_ndarrays=[np.zeros(len(y_test), dtype=np.float32)]),
            train_config=ConfigRecord({}),
            num_rounds=num_rounds,
            evaluate_fn=evaluate_fn,
        )

    return client_app, server_app


def run_federation(clients, X_test, y_test, threshold, num_rounds):
    history = []
    aggregated = []
    unweighted = []
    client_app, server_app = build_apps(clients, X_test, y_test, threshold, num_rounds, history, aggregated, unweighted)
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
        progress({"stage": "preparing", "message": "Loading and preprocessing UCI Adult"})
    X, y, X_test, y_test = prepare_data(cfg)
    weights = cfg["WEIGHTS"]
    if isinstance(weights, dict):
        weights = [weights.get(str(client_id), weights.get(client_id)) for client_id in active_client_ids]
        if any(value is None for value in weights):
            raise ValueError("WEIGHTS is missing an active client")
    partitions, sizes, used_weights = make_partitions(X, y, len(active_client_ids), weights, cfg["SEED"])
    client_params = {str(key): value for key, value in (cfg["CLIENT_PARAMS"] or {}).items()}
    client_optimized = {str(key): value for key, value in (cfg["CLIENT_OPTIMIZED"] or {}).items()}
    clients = [
        GradientBoostingClient(
            client_id,
            partitions[index][0],
            partitions[index][1],
            client_params.get(str(client_id), cfg["GBM_PARAMS"]),
            cfg["SEED"],
            bool(client_optimized.get(str(client_id), cfg["OPTIMIZED"])),
            cfg["GBM_PARAM_GRID"],
        )
        for index, client_id in enumerate(active_client_ids)
    ]
    active_clients = clients

    if progress:
        progress({"stage": "training", "message": f"Federating {len(active_clients)} client(s)"})
    history, aggregated, unweighted = run_federation(active_clients, X_test, y_test, cfg["GBM_THRESHOLD"], cfg["NUM_ROUNDS"])

    if progress:
        progress({"stage": "evaluating", "message": "Building report"})
    central_model = HistGradientBoostingClassifier(random_state=cfg["SEED"], **cfg["GBM_PARAMS"]).fit(X, y)
    central_probs = central_model.predict_proba(X_test)[:, 1]
    comparison = {
        "Central GBM": metrics_from_probs(central_probs, y_test, cfg["GBM_THRESHOLD"]),
        "Federated GBM simple mean": metrics_from_probs(unweighted[-1], y_test, cfg["GBM_THRESHOLD"]),
        "Federated GBM weighted mean": metrics_from_probs(aggregated[-1], y_test, cfg["GBM_THRESHOLD"]),
    }
    client_rows = []
    active_rows = sum(client.num_examples for client in active_clients)
    for client in clients:
        counts = client.class_counts
        client_rows.append(
            {
                "client": client.client_id,
                "rows": int(client.num_examples),
                "share": float(client.num_examples / len(y)),
                "simple_weight": 1 / len(active_clients) if client.client_id in active_client_ids else 0.0,
                "weighted_weight": client.num_examples / active_rows if client.client_id in active_client_ids else 0.0,
                "<=50K": int(counts[0]),
                ">50K": int(counts[1]),
                "connected": client.client_id in active_client_ids,
                "best_params": client.best_params_ if client.client_id in active_client_ids else None,
                "best_score": client.best_score_ if client.client_id in active_client_ids else None,
            }
        )

    return {
        "config": cfg,
        "weights": used_weights.tolist(),
        "clients": client_rows,
        "history": history,
        "comparison": comparison,
        "charts": {
            "class_distribution": class_distribution_chart(client_rows),
            "client_sizes": client_sizes_chart(client_rows),
            "history": history_chart(history),
            "comparison": comparison_chart(comparison),
        },
    }
