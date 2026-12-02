import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from federated_core import DEFAULT_CONFIG, run_experiment

RUN_LOCK = asyncio.Lock()


def rpc_error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": str(message)}}


def progress_sender(websocket, request_id, loop):
    def emit(payload):
        message = {
            "jsonrpc": "2.0",
            "method": "progress",
            "params": {"requestId": request_id, **payload},
        }
        loop.call_soon_threadsafe(lambda: asyncio.create_task(websocket.send(json.dumps(message))))

    return emit


async def dispatch(request, websocket):
    request_id = request.get("id")
    method = request.get("method")
    params = request.get("params") or {}

    if method == "get_config":
        return {"jsonrpc": "2.0", "id": request_id, "result": DEFAULT_CONFIG}

    if method == "run":
        if not isinstance(params, dict):
            return rpc_error(request_id, -32602, "params must be an object")
        active_ids = params.get("activeClientIds")
        config = params.get("config") or {}
        if not isinstance(config, dict):
            return rpc_error(request_id, -32602, "config must be an object")
        loop = asyncio.get_running_loop()
        async with RUN_LOCK:
            result = await asyncio.to_thread(
                run_experiment,
                config,
                active_ids,
                progress_sender(websocket, request_id, loop),
            )
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    return rpc_error(request_id, -32601, f"unknown method: {method}")


async def handle(websocket):
    async for raw in websocket:
        try:
            request = json.loads(raw)
        except json.JSONDecodeError as exc:
            await websocket.send(json.dumps(rpc_error(None, -32700, exc)))
            continue

        try:
            response = await dispatch(request, websocket)
        except Exception as exc:
            response = rpc_error(request.get("id"), -32000, exc)
        if response is not None:
            await websocket.send(json.dumps(response, allow_nan=False))


async def serve(host, port):
    async with websockets.serve(handle, host, port):
        logging.info("Federated RPC listening on ws://%s:%s", host, port)
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description="WebSocket JSON-RPC server for the federated learning UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    asyncio.run(serve(args.host, args.port))


if __name__ == "__main__":
    main()
