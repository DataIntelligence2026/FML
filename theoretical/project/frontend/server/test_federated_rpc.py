import asyncio
import unittest

from server import federated_rpc
from server.federated_rpc import dispatch


class FakeWebSocket:
    def __init__(self):
        self.messages = []

    async def send(self, message):
        self.messages.append(message)


class DispatchTest(unittest.TestCase):
    def test_get_config(self):
        response = asyncio.run(dispatch({"jsonrpc": "2.0", "id": 1, "method": "get_config"}, FakeWebSocket()))
        self.assertEqual(response["result"]["NUM_CLIENTS"], 5)
        self.assertEqual(response["result"]["FEDERATION_MODE"], "gbm_tree_merge")
        self.assertIsNone(response["result"]["TRAIN_DATA"])
        self.assertIsNone(response["result"]["TEST_DATA"])

    def test_unknown_method(self):
        response = asyncio.run(dispatch({"jsonrpc": "2.0", "id": 2, "method": "missing"}, FakeWebSocket()))
        self.assertEqual(response["error"]["code"], -32601)

    def test_run_forwards_federated_config(self):
        captured = {}

        def fake_run(config, active_ids, progress):
            captured["config"] = config
            captured["active_ids"] = active_ids
            return {"clients": []}

        original = federated_rpc.run_experiment
        federated_rpc.run_experiment = fake_run
        try:
            response = asyncio.run(
                dispatch(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "run",
                        "params": {
                            "config": {
                                "NUM_ROUNDS": 3,
                                "FEDERATION_MODE": "gbm_tree_merge",
                                "MLP_HIDDEN_SIZES": [32, 16],
                                "POSITIVE_WEIGHTS": [1],
                                "GBM_OPTIMIZED": True,
                                "CLIENT_PARAMS": {"0": {"n_estimators": 5}},
                                "CLIENT_OPTIMIZED": {"0": True},
                                "CLIENT_USE_SERVER_PARAMS": {"0": False},
                            },
                            "activeClientIds": [0],
                        },
                    },
                    FakeWebSocket(),
                )
            )
        finally:
            federated_rpc.run_experiment = original

        self.assertEqual(response["result"], {"clients": []})
        self.assertEqual(captured["config"]["NUM_ROUNDS"], 3)
        self.assertEqual(captured["config"]["FEDERATION_MODE"], "gbm_tree_merge")
        self.assertEqual(captured["config"]["MLP_HIDDEN_SIZES"], [32, 16])
        self.assertEqual(captured["config"]["POSITIVE_WEIGHTS"], [1])
        self.assertTrue(captured["config"]["GBM_OPTIMIZED"])
        self.assertEqual(captured["config"]["CLIENT_PARAMS"], {"0": {"n_estimators": 5}})
        self.assertEqual(captured["config"]["CLIENT_OPTIMIZED"], {"0": True})
        self.assertEqual(captured["config"]["CLIENT_USE_SERVER_PARAMS"], {"0": False})
        self.assertEqual(captured["active_ids"], [0])


if __name__ == "__main__":
    unittest.main()
