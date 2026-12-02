# Frontend roadmap

Planned changes for the federated-learning UI. Main files: `src/App.tsx`, `src/types.ts`, `src/styles.css`, `src/rpc.ts`. Two items need a matching backend change (marked below).

## Current state

- `App.tsx` builds one server node + `NUM_CLIENTS` client nodes and resets edges when `NUM_CLIENTS` changes.
- `activeIds` is already derived from edges pointing at the server, and `run()` passes it to `rpc.run()` (`src/rpc.ts:76`). Only that subset is federated today.
- Hyperparameters (`GBM_PARAMS`, `OPTIMIZED`, `WEIGHTS`) live in one global sidebar config; nodes only show a label and a `federated` badge.
- Sidebar shows Run, Parameters and Report panels stacked; no view switch.
- Weights are a single free-text comma-separated input.

## 1. Sidebar parameter/report switch

- Add `sidebarView: "parameters" | "report"` state in `App.tsx`.
- Put a two-state toggle at the top of `<aside>` ("Parameters" / "Report"); render only the selected panel. Keep the Run panel pinned above it so a run can always be started.
- Add tab styles in `styles.css` (selected state, hover, disabled when no report yet).
- Done when: switching tabs hides the other view and the run controls stay visible.

## 2. Federation follows edges; edges can be removed

- Keep `activeIds` as the single source of truth from edges into `server`; `run()` and the "N client(s) connected" counter already use it — do not add a separate selection state.
- Make removal explicit: allow edge selection/deletion (`deleteKeyCode` / `onEdgesDelete`, or a delete button on the edge or client badge) and call the existing `onEdgesChange` path so removing an edge immediately drops the client from `activeIds` and its `federated` badge.
- Keep `onConnect`'s normalization (server→client becomes client→server) and duplicate-edge filter; reconnecting after a delete must work.
- Verify with `report.clients[].connected` and the run button state: clients without an edge are never federated.
- Done when: deleting an edge excludes that client from the next run; re-adding it includes it again.

## 3. Per-client weights in the sidebar

- Replace the single "Weights" text input with one number input per used client, labelled `Client <id>:` and generated from `activeIds` (the edge-connected clients). Show a hint when no client is connected.
- Store as `Record<number, number>` (or an array aligned with `activeIds`) in state instead of `weightsDraft`; serialize to `WEIGHTS` in the order of `activeIds` when calling `run()`.
- Validate: positive numbers, sensible default (equal weights for the connected clients), no NaN/empty values.
- Backend dependency: `federated_core.normalize_config()` currently expects `WEIGHTS` to have `NUM_CLIENTS` entries and partitions all `NUM_CLIENTS`. The RPC payload must carry per-active-client weights and the core must partition only the active clients (or accept a weights map keyed by client id) before this can work end to end.
- Done when: each connected client has its own weight input, and changing one changes the data share of that client in the report.

## 4. Server node: hyperparameters and data overview

- Extend `ServerNode` with editable global hyperparameters (the `GBM_PARAMS` fields currently in the sidebar) and a compact data overview: data path, total rows, class split (from `report.clients` totals once a run exists, placeholder before).
- Keep server params in the existing config state; sidebar and node must stay in sync (one source of truth, no duplicated inputs).
- Done when: editing a server param in the node changes the value used for the central model and as the default for clients.

## 5. Client nodes: local hyperparameters and data overview

- Extend node data (`FlowNodeData` in `App.tsx`, mirrored in `types.ts`) with `params`, `useServerParams`, `optimized`, and `dataOverview` (rows, share, `<=50K` / `>50K` counts from `report.clients`).
- Show the hyperparameter inputs inside each `ClientNode`, plus a small overview table/badges. Show a placeholder until the first run.
- Add a "Use server hyperparameters" checkbox to every client:
  - checked: inputs disabled and values mirror `config.GBM_PARAMS`;
  - unchecked: inputs editable with the client's local values.
- Pass resolved per-client params (server values when checked, local otherwise) in the run payload.
- Decide on toggle-back behaviour (keep or discard local edits) and reflect it in the UI.
- Done when: the checkbox visibly disables input and the values used in training match what the node shows.

## 6. Per-client Grid Search toggle

- Replace the global `OPTIMIZED` checkbox with an "Optimized (Grid Search)" checkbox on each client node. Keep the global value as the initial default for all clients.
- Send the flag per client via `rpc.run()`; the core must use it in `GradientBoostingClient.fit()` instead of one global `cfg["OPTIMIZED"]` (see backend dependency below). The param grid can stay global for now; per-client grids are a follow-up.
- Show `best_params` / `best_score` from `report.clients` on the node when optimized was enabled.
- Backend dependency: extend the `run` RPC parameters with a per-client override map and have `run_experiment()` apply it when constructing each `GradientBoostingClient`.
- Done when: toggling one client changes only that client's fit path and its reported best params/score.

## 7. Verification

- `npm run typecheck` and `npm run build` in `theoretical/project/frontend`.
- `python -m unittest server/test_federated_rpc.py` for the RPC payload changes (add a dispatch test for per-client overrides).
- Manual pass: no edge → run disabled; delete one of two edges → only one client federated; reconnect → client federated again; toggle "use server hyperparameters" → inputs disabled; toggle optimized on one client → only that client reports grid-search best params; sidebar switch → correct panel shown.

## Open decisions

- "Used client" for weights means the edge-connected clients; if it should mean all `NUM_CLIENTS` partitions regardless of edges, keep the inputs keyed to `NUM_CLIENTS` instead.
- Whether local hyperparameter edits survive toggling "use server hyperparameters" off and on again.
- Whether the server node's hyperparameters are editable globally and inherited, or display-only with clients overriding them.
