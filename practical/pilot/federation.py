"""One Flower simulation on this computer. Each client owns one bank."""
from __future__ import annotations

import json
import logging
import os
from hashlib import sha256

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")

import pandas as pd
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MessageType, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation

from practical.bank_data import load_manifest
from .validation import BANKS, training_rows


def fingerprint(arrays: ArrayRecord) -> str:
    return sha256(b"".join(layer.tobytes() for layer in arrays.to_numpy_ndarrays())).hexdigest()


def network_update(bank: str, incoming: ArrayRecord, recipe: dict, step: int):
    import torch
    from theoretical.federated_model import get_parameters, set_parameters
    from .networks import new_network, train_epochs, training_tensors

    torch.set_num_threads(1)
    model = new_network(recipe, recipe["seed"])
    # Continue the server model. Save the fingerprint before the first local update.
    set_parameters(model, incoming.to_numpy_ndarrays())
    loaded = fingerprint(ArrayRecord(numpy_ndarrays=get_parameters(model)))
    train_data = training_tensors(bank)
    seed = recipe["seed"] + 10 * step + BANKS.index(bank)
    train_epochs(model, train_data, recipe, epochs=recipe["local_epochs"], seed=seed)
    return ArrayRecord(numpy_ndarrays=get_parameters(model)), loaded, len(train_data[1])


def tree_update(bank: str, incoming: ArrayRecord, recipe: dict, step: int):
    from .boosting import matrix
    from .tree_updates import continue_cycle, grow_trees

    train = matrix(*training_rows(bank))
    loaded = fingerprint(incoming)
    if recipe["method"] == "cyclic":
        update = continue_cycle(bank, train, incoming, recipe, step)
    else:
        update = grow_trees(bank, train, incoming, recipe, step)
    return update, loaded, train.num_row()


def svm_arrays(model) -> ArrayRecord:
    return ArrayRecord(numpy_ndarrays=[model.weights, model.intercept])


def svm_from_arrays(arrays: ArrayRecord, recipe: dict):
    from .svm import LinearSVM

    weights, intercept = arrays.to_numpy_ndarrays()
    return LinearSVM(weights, intercept, recipe["use_bands"])


def svm_update(bank: str, incoming: ArrayRecord, recipe: dict, step: int):
    from .svm import design_matrix, train_svm

    start = svm_from_arrays(incoming, recipe)
    loaded = fingerprint(svm_arrays(start))
    features, labels = training_rows(bank)
    matrix = design_matrix(features, start.use_bands)
    seed = recipe["seed"] + 10 * step + BANKS.index(bank)
    updated = train_svm(matrix, labels, start, recipe, epochs=recipe["local_epochs"], seed=seed)
    return svm_arrays(updated), loaded, len(labels)


def bank_app() -> ClientApp:
    app = ClientApp()

    @app.query()
    def identify(message: Message, context: Context) -> Message:
        index = int(context.node_config["partition-id"])
        return Message(RecordDict({"identity": ConfigRecord({"index": index})}), reply_to=message)

    @app.train()
    def train(message: Message, context: Context) -> Message:
        bank = BANKS[int(context.node_config["partition-id"])]
        config = message.content["config"]
        recipe = json.loads(config["recipe"])
        step = config["server-round"]
        if recipe.get("method") in ("bagging", "cyclic"):
            update, loaded, count = tree_update(bank, message.content["arrays"], recipe, step)
        elif recipe.get("method") == "svm":
            update, loaded, count = svm_update(bank, message.content["arrays"], recipe, step)
        else:
            update, loaded, count = network_update(bank, message.content["arrays"], recipe, step)
        return Message(RecordDict({
            "arrays": update,
            "metrics": MetricRecord({"num-examples": count}),
            "audit": ConfigRecord({"bank": bank, "step": step, "loaded": loaded}),
        }), reply_to=message)

    return app


def check_replies(replies: list[Message], expected: tuple, step: int, sent: str, counts: dict):
    received = {}
    for reply in replies:
        if reply.has_error():
            raise RuntimeError(f"Step {step}: {reply.error.reason}")
        audit = reply.content["audit"]
        bank = audit["bank"]
        if bank not in expected or bank in received or audit["step"] != step:
            raise RuntimeError(f"Unexpected reply from {bank} at step {step}")
        if audit["loaded"] != sent:
            raise RuntimeError(f"{bank} received the wrong model at step {step}")
        if reply.content["metrics"]["num-examples"] != counts[bank]:
            raise RuntimeError(f"Incorrect training count for {bank}")
        received[bank] = reply
    if set(received) != set(expected):
        raise RuntimeError(f"Missing replies at step {step}: {set(expected) - set(received)}")
    return [received[bank] for bank in expected]


def start_fedavg(recipe: dict):
    strategy = FedAvg(
        min_train_nodes=len(BANKS), min_available_nodes=len(BANKS), weighted_by_key="num-examples"
    )
    if recipe.get("method") == "svm":
        from .svm import initial_model

        return strategy, svm_arrays(initial_model(recipe["use_bands"]))

    from theoretical.federated_model import get_parameters
    from .networks import new_network

    initial = new_network(recipe, recipe["seed"])
    return strategy, ArrayRecord(numpy_ndarrays=get_parameters(initial))


def bank_order(grid: Grid) -> dict[int, int]:
    """Flower node IDs change on startup. Map them to A, B and C for cyclic training."""
    requests = [Message(RecordDict(), dst_node_id=node, message_type=MessageType.QUERY)
                for node in grid.get_node_ids()]
    order = {}
    for reply in grid.send_and_receive(requests, timeout=120):
        if reply.has_error():
            raise RuntimeError(reply.error.reason)
        order[reply.metadata.src_node_id] = reply.content["identity"]["index"] + 1
    if sorted(order.values()) != list(range(1, len(BANKS) + 1)):
        raise RuntimeError("Could not identify all three Flower clients.")
    return order


def run_rounds(grid: Grid, recipe: dict, on_checkpoint=None):
    """The strategy chooses clients and combines updates. Keep the handoff visible."""
    cyclic = recipe.get("method") == "cyclic"
    if recipe.get("method") in ("bagging", "cyclic"):
        from .tree_updates import start_trees
        strategy, shared = start_trees(recipe)
        if cyclic:
            strategy.registered_nodes = bank_order(grid)
    else:
        strategy, shared = start_fedavg(recipe)
    counts = {bank: sizes["train"] for bank, sizes in load_manifest()["rows"].items()}
    history = []
    for step in range(1, recipe["budget"] + 1):
        sent = fingerprint(shared)
        config = ConfigRecord({"recipe": json.dumps(recipe)})
        requests = strategy.configure_train(step, shared, config, grid)
        replies = list(grid.send_and_receive(requests, timeout=300))
        expected = (BANKS[(step - 1) % len(BANKS)],) if cyclic else BANKS
        replies = check_replies(replies, expected, step, sent, counts)
        shared, _ = strategy.aggregate_train(step, replies)
        after = fingerprint(shared)
        if sent == after:
            raise RuntimeError(f"No change at step {step}")
        for reply in replies:
            history.append({**reply.content["audit"], "server_sent": sent, "server_after": after,
                            "training_rows": reply.content["metrics"]["num-examples"]})
        if on_checkpoint:
            on_checkpoint(recipe, step, shared)
        elif step == 1 or step % 5 == 0 or step == recipe["budget"]:
            print(f"Step {step}/{recipe['budget']} | {sent[:12]} -> {after[:12]}", flush=True)
    return shared, pd.DataFrame(history)


def simulate(recipes: list[dict], on_checkpoint=None) -> list:
    """Start Ray once. Each recipe begins with a fresh server model."""
    server = ServerApp()
    results = []

    @server.main()
    def main(grid: Grid, context: Context) -> None:
        for recipe in recipes:
            print("Starting", recipe.get("method", "FedAvg"), flush=True)
            arrays, rounds = run_rounds(grid, recipe, on_checkpoint)
            if on_checkpoint:
                print("Validation run complete", recipe, flush=True)
                results.append(None)
            else:
                results.append((arrays, rounds))

    logger = logging.getLogger("flwr")
    old_level = logger.level
    # Ray normally sets OMP_NUM_THREADS from the requested CPUs. A different
    # thread count changes XGBoost's row sampling even with an identical seed.
    threads = 1
    if recipes[0].get("method") in ("bagging", "cyclic"):
        from .boosting import XGB_THREADS

        threads = XGB_THREADS
    previous_threads = os.environ.get("OMP_NUM_THREADS")
    try:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        logger.setLevel(logging.WARNING)
        run_simulation(
            server_app=server, client_app=bank_app(), num_supernodes=len(BANKS),
            backend_config={
                "init_args": {"address": "local", "_node_ip_address": "127.0.0.1",
                              "num_cpus": len(BANKS) * threads, "log_to_driver": False},
                "client_resources": {"num_cpus": threads, "num_gpus": 0.0},
            },
        )
    finally:
        logger.setLevel(old_level)
        if previous_threads is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = previous_threads
    if len(results) != len(recipes):
        raise RuntimeError("The simulation did not finish all runs.")
    return results


def federated_network(recipe: dict):
    from theoretical.federated_model import set_parameters
    from .networks import new_network

    (arrays, rounds), = simulate([recipe])
    model = new_network(recipe, recipe["seed"])
    set_parameters(model, arrays.to_numpy_ndarrays())
    return model.eval(), rounds


def federated_svm(recipe: dict):
    (arrays, rounds), = simulate([recipe])
    return svm_from_arrays(arrays, recipe), rounds


def federated_boosters(recipes: list[dict]):
    """Share the Ray startup cost. Each strategy starts with an empty model."""
    from .tree_updates import decode

    runs = []
    for recipe, (arrays, history) in zip(recipes, simulate(recipes), strict=True):
        model = decode(arrays)
        per_step = recipe["trees_per_turn"] if recipe["method"] == "cyclic" else len(BANKS)
        if model.num_boosted_rounds() != recipe["budget"] * per_step:
            raise RuntimeError("The aggregated model has an unexpected tree count.")
        runs.append((model, history))
    return runs
