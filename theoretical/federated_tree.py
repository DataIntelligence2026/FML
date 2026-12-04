"""Local GBM clients and a tree-list merge for federated inference."""

import numpy as np
from scipy.special import expit
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

GBM_PARAM_ALIASES = {"max_iter": "n_estimators"}
INT_GBM_PARAMS = {"n_estimators", "max_depth", "max_leaf_nodes", "min_samples_leaf"}
FLOAT_GBM_PARAMS = {"learning_rate", "subsample", "ccp_alpha"}
GBM_PARAM_KEYS = INT_GBM_PARAMS | FLOAT_GBM_PARAMS


def _normalize_value(key, value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name}[{key}] must be a finite number")
    if key in INT_GBM_PARAMS:
        if not float(value).is_integer() or value < 1:
            raise ValueError(f"{name}[{key}] must be a positive integer")
        return int(value)
    return float(value)


def normalize_gbm_params(params, name="GBM_PARAMS"):
    if not isinstance(params, dict) or not params:
        raise ValueError(f"{name} must be a non-empty object")
    normalized = {}
    for key, value in params.items():
        key = GBM_PARAM_ALIASES.get(key, key)
        if key == "l2_regularization":
            raise ValueError("l2_regularization is not supported; use ccp_alpha instead")
        if key not in GBM_PARAM_KEYS:
            raise ValueError(f"{name} contains unknown parameter: {key}")
        normalized[key] = _normalize_value(key, value, name)
    return normalized


def normalize_gbm_grid(grid, name="GBM_PARAM_GRID"):
    if not isinstance(grid, dict) or not grid:
        raise ValueError(f"{name} must be a non-empty object")
    normalized = {}
    for key, values in grid.items():
        key = GBM_PARAM_ALIASES.get(key, key)
        if key == "l2_regularization":
            raise ValueError("l2_regularization is not supported; use ccp_alpha instead")
        if key not in GBM_PARAM_KEYS:
            raise ValueError(f"{name} contains unknown parameter: {key}")
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"{name}[{key}] must be a non-empty list")
        normalized[key] = [_normalize_value(key, value, name) for value in values]
    return normalized


class GradientBoostingClient:
    """A client that trains its own GBM and exposes its trees for merging."""

    def __init__(
        self,
        client_id,
        X_data,
        y_data,
        local_params,
        server_params,
        use_server_params,
        optimized,
        param_grid,
        seed,
    ):
        self.client_id = client_id
        self.X_data = X_data
        self.y_data = y_data
        self.local_params = local_params
        self.server_params = server_params
        self.use_server_params = bool(use_server_params)
        self.optimized = bool(optimized)
        self.param_grid = param_grid
        self.seed = int(seed)
        self.model = None
        self.base_score = None
        self.best_params = None
        self.best_score = None

    @property
    def num_examples(self):
        return len(self.y_data)

    @property
    def class_counts(self):
        return np.array([np.count_nonzero(self.y_data == label) for label in (0, 1)])

    def selected_params(self):
        return self.server_params if self.use_server_params else self.local_params

    def fit(self):
        params = self.selected_params()
        if self.optimized:
            search = GridSearchCV(
                GradientBoostingClassifier(random_state=self.seed, **params),
                param_grid=self.param_grid,
                scoring="f1",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed),
                n_jobs=1,
                refit=True,
            )
            search.fit(self.X_data, self.y_data)
            self.model = search.best_estimator_
            self.best_params = {**params, **search.best_params_}
            self.best_score = float(search.best_score_)
        else:
            self.model = GradientBoostingClassifier(random_state=self.seed, **params)
            self.model.fit(self.X_data, self.y_data)
            self.best_params = dict(params)
        self.base_score = float(self.model._raw_predict_init(self.X_data[:1]).ravel()[0])
        return self


class MergedGBM:
    """One tree ensemble assembled from weighted local GBM trees."""

    def __init__(self, trees, base_score):
        self.trees = list(trees)
        self.base_score = float(base_score)

    def decision_function(self, X):
        scores = np.full(len(X), self.base_score, dtype=np.float64)
        for tree, weight in self.trees:
            scores += weight * tree.predict(X)
        return scores

    def predict_proba(self, X):
        positive = expit(self.decision_function(X))
        return np.column_stack((1.0 - positive, positive))


def merge_tree_models(clients, weights):
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("Tree merge weights must sum to a positive number")
    base_score = sum(weight / total * client.base_score for client, weight in zip(clients, weights))
    trees = []
    for client, weight in zip(clients, weights):
        scale = weight / total * client.model.learning_rate
        for tree in client.model.estimators_[:, 0]:
            trees.append((tree, scale))
    return MergedGBM(trees, base_score)


def local_probability_ensemble(clients, weights, X):
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("Ensemble weights must sum to a positive number")
    probabilities = np.zeros(len(X), dtype=np.float64)
    for client, weight in zip(clients, weights):
        probabilities += weight / total * client.model.predict_proba(X)[:, 1]
    return probabilities
