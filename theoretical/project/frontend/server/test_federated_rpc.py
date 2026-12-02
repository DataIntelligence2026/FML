import asyncio
import unittest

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

    def test_unknown_method(self):
        response = asyncio.run(dispatch({"jsonrpc": "2.0", "id": 2, "method": "missing"}, FakeWebSocket()))
        self.assertEqual(response["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
