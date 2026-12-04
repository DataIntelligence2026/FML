import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from federated_core import fit_central_gbm, make_label_skew_partitions, normalize_config, prepare_data
from federated_model import BinaryMLP, get_parameters, predict_proba, set_parameters, train_local
from federated_tree import (
    GradientBoostingClient,
    local_probability_ensemble,
    merge_tree_models,
    normalize_gbm_grid,
    normalize_gbm_params,
)


def toy_data(seed=0, rows=180):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 3))
    labels = ((features[:, 0] + 0.3 * features[:, 1]) > 0).astype(int)
    return features, labels


def practical_frame(rows=60, bank="Bank A"):
    return pd.DataFrame(
        {
            "institute": [bank] * rows,
            "age": range(rows),
            "workclass": ["Private"] * rows,
            "education": ["Bachelors"] * rows,
            "educational-num": [13] * rows,
            "marital-status": ["Married"] * rows,
            "occupation": ["Exec"] * rows,
            "relationship": ["Husband"] * rows,
            "race": ["White"] * rows,
            "gender": ["Male"] * rows,
            "capital-gain": [0] * rows,
            "capital-loss": [0] * rows,
            "hours-per-week": [40] * rows,
            "native-country": ["United-States"] * rows,
            "income": [">50K" if index % 2 else "<=50K" for index in range(rows)],
        }
    )


class FederatedModelTest(unittest.TestCase):
    def test_parameters_round_trip(self):
        model = BinaryMLP(4, [8, 4], 0.0)
        parameters = get_parameters(model)
        target = BinaryMLP(4, [8, 4], 0.0)
        set_parameters(target, parameters)
        for left, right in zip(get_parameters(model), get_parameters(target)):
            np.testing.assert_array_equal(left, right)

    def test_parameters_are_independent_copies(self):
        model = BinaryMLP(4, [8], 0.0)
        snapshot = [values.copy() for values in get_parameters(model)]
        parameters = get_parameters(model)
        parameters[0].fill(0)
        for left, right in zip(get_parameters(model), snapshot):
            np.testing.assert_array_equal(left, right)

    def test_label_skew_partitions_keep_rows_and_skew(self):
        features = np.arange(200, dtype=np.float32).reshape(100, 2)
        labels = np.array([0] * 70 + [1] * 30)
        partitions, sizes, used_weights = make_label_skew_partitions(
            features, labels, 3, [1, 1, 1], [1, 1, 8], 0
        )
        self.assertEqual(sum(len(part[1]) for part in partitions), 100)
        self.assertEqual([int(part[1].sum()) for part in partitions], [3, 3, 24])
        self.assertEqual(sizes.tolist(), [33, 33, 34])
        self.assertEqual(used_weights.tolist(), [1, 1, 1])

    def test_central_gbm_grid_search_returns_tuning_result(self):
        features, labels = toy_data()
        config = normalize_config(
            {
                "GBM_OPTIMIZED": True,
                "GBM_PARAM_GRID": {"max_iter": [5, 10], "max_leaf_nodes": [3]},
            }
        )
        model, result = fit_central_gbm(features, labels, config)
        self.assertTrue(hasattr(model, "predict_proba"))
        self.assertIn("n_estimators", result["best_params"])
        self.assertIsInstance(result["best_score"], float)

    def test_local_training_learns_a_separable_problem(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(256, 4)).astype(np.float32)
        labels = (features[:, 0] > 0).astype(np.float32)
        torch.manual_seed(0)
        model = BinaryMLP(4, [8], 0.0)

        train_local(model, features, labels, epochs=5, batch_size=64, learning_rate=0.01, seed=0)

        predicted = (predict_proba(model, features) >= 0.5).astype(int)
        self.assertGreater((predicted == labels).mean(), 0.75)

    def test_gbm_parameter_aliases_and_validation(self):
        self.assertEqual(normalize_gbm_params({"max_iter": 12})["n_estimators"], 12)
        self.assertEqual(normalize_gbm_grid({"n_estimators": [4, 8]})["n_estimators"], [4, 8])
        with self.assertRaises(ValueError):
            normalize_gbm_params({"l2_regularization": 1.0})

    def test_tree_merge_single_client_matches_local_predictions(self):
        features, labels = toy_data()
        params = {"n_estimators": 6, "max_depth": 2, "learning_rate": 0.1}
        client = GradientBoostingClient(0, features, labels, params, params, True, False, {}, 0).fit()
        merged = merge_tree_models([client], [len(labels)])

        np.testing.assert_allclose(merged.decision_function(features), client.model.decision_function(features))

    def test_tree_merge_is_a_weighted_raw_score_average(self):
        features, labels = toy_data()
        left = GradientBoostingClient(
            0, features[:90], labels[:90], {"n_estimators": 5}, {"n_estimators": 5}, True, False, {}, 0
        ).fit()
        right = GradientBoostingClient(
            1, features[90:], labels[90:], {"n_estimators": 5}, {"n_estimators": 5}, True, False, {}, 1
        ).fit()
        weights = [left.num_examples, right.num_examples]
        merged = merge_tree_models([left, right], weights)

        expected = (
            weights[0] * left.model.decision_function(features)
            + weights[1] * right.model.decision_function(features)
        ) / sum(weights)
        np.testing.assert_allclose(merged.decision_function(features), expected)

        probabilities = local_probability_ensemble([left, right], weights, features)
        expected_probabilities = (
            weights[0] * left.model.predict_proba(features)[:, 1]
            + weights[1] * right.model.predict_proba(features)[:, 1]
        ) / sum(weights)
        np.testing.assert_allclose(probabilities, expected_probabilities)

    def test_client_server_parameter_switch_and_local_grid_search(self):
        features, labels = toy_data()
        local = {"n_estimators": 2, "max_depth": 1}
        server = {"n_estimators": 6, "max_depth": 2}

        server_client = GradientBoostingClient(0, features, labels, local, server, True, False, {}, 0).fit()
        self.assertEqual(server_client.model.n_estimators, 6)
        self.assertEqual(server_client.model.max_depth, 2)
        self.assertEqual(server_client.best_params, server)

        local_client = GradientBoostingClient(0, features, labels, local, server, False, False, {}, 0).fit()
        self.assertEqual(local_client.model.n_estimators, 2)
        self.assertEqual(local_client.model.max_depth, 1)
        self.assertEqual(local_client.best_params, local)

        searched = GradientBoostingClient(
            0, features, labels, local, server, False, True, {"n_estimators": [4]}, 0
        ).fit()
        self.assertEqual(searched.model.n_estimators, 4)
        self.assertEqual(searched.model.max_depth, 1)
        self.assertEqual(searched.best_params, {"n_estimators": 4, "max_depth": 1})
        self.assertIsInstance(searched.best_score, float)

    def test_prepare_data_accepts_practical_schema_and_splits_without_test_file(self):
        rows = 60
        with tempfile.TemporaryDirectory() as directory:
            train_path = Path(directory) / "BankA.csv"
            practical_frame(rows).to_csv(train_path, index=False)
            config = normalize_config({"TRAIN_DATA": str(train_path), "TEST_DATA": None, "SEED": 1})
            partitions, X, y, X_test, y_test = prepare_data(config, [0])

        self.assertIsNone(partitions)
        self.assertEqual(len(y) + len(y_test), rows)
        self.assertEqual(set(np.unique(y_test)), {0, 1})
        self.assertEqual(X.shape[0], len(y))
        self.assertEqual(X_test.shape[0], len(y_test))
        self.assertGreater(X.shape[1], 1)

    def test_prepare_data_uses_one_file_per_client(self):
        with tempfile.TemporaryDirectory() as directory:
            bank_a = Path(directory) / "BankA.csv"
            bank_b = Path(directory) / "BankB.csv"
            practical_frame(40, "Bank A").to_csv(bank_a, index=False)
            practical_frame(100, "Bank B").to_csv(bank_b, index=False)
            config = normalize_config(
                {
                    "TRAIN_DATA": None,
                    "TEST_DATA": "/no/such/server/test.csv",
                    "CLIENT_DATA": {"0": str(bank_a), "1": str(bank_b)},
                    "SEED": 1,
                }
            )
            partitions, X, y, X_test, y_test = prepare_data(config, [0, 1])

        self.assertEqual(len(partitions), 2)
        self.assertEqual(len(partitions[0][1]), 32)
        self.assertEqual(len(partitions[1][1]), 80)
        self.assertEqual(X.shape[1], partitions[0][0].shape[1])
        self.assertEqual(X.shape[1], partitions[1][0].shape[1])
        self.assertEqual(len(y_test), 28)
        self.assertEqual(sum(len(partition[1]) for partition in partitions) + len(y_test), 140)
        self.assertEqual(set(np.unique(y_test)), {0, 1})

    def test_server_data_is_required_without_client_files(self):
        config = normalize_config({"TRAIN_DATA": None, "TEST_DATA": None})
        with self.assertRaises(ValueError):
            prepare_data(config, [0])

    def test_normalize_config_keeps_per_client_gbm_settings(self):
        config = normalize_config(
            {
                "FEDERATION_MODE": "gbm_tree_merge",
                "CLIENT_PARAMS": {"0": {"max_iter": 4}},
                "CLIENT_OPTIMIZED": {"0": True},
                "CLIENT_USE_SERVER_PARAMS": {"0": False},
            }
        )
        self.assertEqual(config["CLIENT_PARAMS"]["0"]["n_estimators"], 4)
        self.assertTrue(config["CLIENT_OPTIMIZED"]["0"])
        self.assertFalse(config["CLIENT_USE_SERVER_PARAMS"]["0"])


if __name__ == "__main__":
    unittest.main()
