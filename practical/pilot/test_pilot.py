"""Fast checks with small synthetic data. No bank files or Ray processes required."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from flwr.app import ArrayRecord
from flwr.serverapp.strategy.strategy_utils import aggregate_bagging
from sklearn.metrics import f1_score

from .boosting import matrix
from .federation import check_replies, simulate
from .tree_updates import continue_cycle, decode, grow_trees
from .uncertainty import paired_intervals
from .validation import BANKS, RECORDS, SEEDS, THRESHOLDS, selected, training_rows, validation_curve


class PilotTests(unittest.TestCase):
    def test_ray_matches_the_tree_search_and_restores_threads_on_failure(self):
        def check_launch(**options):
            resources = options["backend_config"]["client_resources"]
            self.assertEqual(resources["num_cpus"], 3)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "3")
            raise RuntimeError("stop after launch check")

        with patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}):
            with patch("practical.pilot.federation.run_simulation", side_effect=check_launch):
                with self.assertRaisesRegex(RuntimeError, "stop after launch check"):
                    simulate([{"method": "bagging"}, {"method": "cyclic"}])
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")

    def test_selected_models_match_three_seed_records(self):
        from .tune import CENTRAL_NETS, FEDERATED_NETS, LOCAL_NETS, TREE_CANDIDATES
        from .tune_updates import BAGGING, CYCLIC

        candidates = {"nn_central": CENTRAL_NETS, "nn_federated": FEDERATED_NETS,
                      "xgb_central": TREE_CANDIDATES, "xgb_bagging": BAGGING, "xgb_cyclic": CYCLIC}
        for bank in BANKS:
            candidates["nn_" + bank.replace(" ", "")] = LOCAL_NETS
            candidates["xgb_" + bank.replace(" ", "")] = TREE_CANDIDATES
        for name, options in candidates.items():
            with self.subTest(model=name):
                trials = pd.read_csv(RECORDS / f"{name}.csv")
                seeds = trials[[f"seed_{seed}" for seed in SEEDS]]
                np.testing.assert_allclose(seeds.mean(axis=1), trials.validation_f1, atol=1e-8)
                np.testing.assert_allclose(seeds.std(axis=1), trials.seed_sd, atol=1e-8)
                self.assertTrue(trials.validation_f1.is_monotonic_decreasing)
                best = trials.iloc[0]
                expected = dict(options[int(best.candidate)], seed=42, budget=int(best.budget),
                                threshold=float(best.threshold))
                self.assertEqual(selected(name), expected)

    def test_paired_draws_keep_identical_profiles_together(self):
        labels = np.array([1, 0, 1, 0])
        profiles = np.array([1, 1, 2, 2])
        predictions = {"local": np.array([1, 0, 1, 0], dtype=bool),
                       "shared": np.ones(4, dtype=bool)}
        bounds = paired_intervals(labels, profiles, predictions, repeats=100)
        np.testing.assert_array_equal(bounds["local"], [0, 0])
        np.testing.assert_allclose(bounds["shared"], [-100 / 3, -100 / 3])

    def test_validation_curve_includes_ties(self):
        labels = np.array([0, 1, 0, 1, 0, 1])
        scores = np.array([0.00, 0.10, 0.35, 0.50, 0.80, 1.00])
        expected = [f1_score(labels, scores >= threshold) for threshold in THRESHOLDS]
        np.testing.assert_allclose(validation_curve(labels, scores), expected)

    @patch("practical.pilot.validation.read_split")
    def test_local_training_reads_only_its_bank(self, read):
        for bank in BANKS:
            read.reset_mock()
            training_rows(bank)
            read.assert_called_once_with(bank, "train")
        with self.assertRaises(ValueError):
            training_rows("federated")

    def test_handoff_requires_each_bank_once(self):
        counts = dict(zip(BANKS, [7, 11, 13]))

        def reply(bank, loaded="round1"):
            return SimpleNamespace(
                has_error=lambda: False,
                content={"audit": {"bank": bank, "loaded": loaded, "step": 2},
                         "metrics": {"num-examples": counts[bank]}},
            )

        good = [reply(bank) for bank in BANKS]
        self.assertEqual(check_replies(good[::-1], BANKS, 2, "round1", counts), good)
        for replies in (good[:2], good[:2] + good[:1], good[:2] + [reply(BANKS[2], "initial")]):
            with self.assertRaises(RuntimeError):
                check_replies(replies, BANKS, 2, "round1", counts)
        with self.assertRaisesRegex(RuntimeError, "training count"):
            check_replies(good, BANKS, 2, "round1", dict.fromkeys(BANKS, 3))

    def test_cyclic_passes_the_complete_ensemble(self):
        train = toy_data()
        recipe = dict(seed=42, eta=0.07, min_child_weight=1, depth=3, l2=2, trees_per_turn=5)
        shared = ArrayRecord([np.empty(0, np.uint8)])
        previous = []
        for step, bank in enumerate(BANKS * 2, 1):
            shared = continue_cycle(bank, train, shared, recipe, step)
            trees = decode(shared).get_dump()
            self.assertEqual(len(trees), step * 5)
            self.assertEqual(trees[:len(previous)], previous)
            previous = trees

    def test_bagging_adds_only_three_new_trees(self):
        train = toy_data()
        recipe = dict(seed=42, eta=0.07, min_child_weight=1, depth=3, l2=2)
        shared = ArrayRecord([np.empty(0, np.uint8)])
        for step in (1, 2):
            combined = shared["0"].numpy().tobytes()
            for bank in BANKS:
                update = grow_trees(bank, train, shared, recipe, step)
                self.assertEqual(decode(update).num_boosted_rounds(), 1)
                combined = aggregate_bagging(combined, update["0"].numpy().tobytes())
            shared = ArrayRecord([np.frombuffer(combined, dtype=np.uint8)])
            self.assertEqual(decode(shared).num_boosted_rounds(), step * 3)


def toy_data():
    features = np.random.default_rng(42).standard_normal((300, 6))
    return matrix(features, (features[:, 0] > 0).astype(int))
