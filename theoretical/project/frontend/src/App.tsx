import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Background,
  Controls,
  Handle,
  MiniMap,
  Position,
  ReactFlow,
  useEdgesState,
  useNodesState,
  type Connection,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { RpcClient, type Progress } from "./rpc";
import type { ClientConfig, Report } from "./types";

const RPC_URL = "ws://127.0.0.1:8765";

interface FlowNodeData extends Record<string, unknown> {
  label: string;
  detail: string;
  connected?: boolean;
}

function ServerNode({ data }: NodeProps) {
  const node = data as FlowNodeData;
  return (
    <div className="flow-node server-node">
      <Handle id="in" type="target" position={Position.Left} />
      <strong>{node.label}</strong>
      <span>{node.detail}</span>
    </div>
  );
}

function ClientNode({ data }: NodeProps) {
  const node = data as FlowNodeData;
  return (
    <div className={`flow-node client-node ${node.connected ? "connected" : ""}`}>
      <Handle id="out" type="source" position={Position.Right} />
      <strong>{node.label}</strong>
      <span>{node.connected ? "federated" : node.detail}</span>
    </div>
  );
}

const nodeTypes = { server: ServerNode, client: ClientNode };

function cell(value: unknown): string {
  if (value === null || value === undefined) return "-";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(3);
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function DataTable<T extends object>({ rows }: { rows: T[] }) {
  const columns = Object.keys((rows[0] ?? {}) as Record<string, unknown>);
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column}>{column}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map((column) => (
                <td key={column}>{cell((row as Record<string, unknown>)[column])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const rpcRef = useRef<RpcClient | null>(null);
  const [status, setStatus] = useState("Connecting…");
  const [error, setError] = useState("");
  const [config, setConfig] = useState<ClientConfig | null>(null);
  const [weightsDraft, setWeightsDraft] = useState("");
  const [paramsDraft, setParamsDraft] = useState("{}");
  const [gridDraft, setGridDraft] = useState("{}");
  const [nodes, setNodes, onNodesChange] = useNodesState([] as Node[]);
  const [edges, setEdges, onEdgesChange] = useEdgesState([] as Edge[]);
  const [report, setReport] = useState<Report | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [running, setRunning] = useState(false);
  const numClients = config?.NUM_CLIENTS;

  const connect = useCallback(async () => {
    const client = new RpcClient();
    rpcRef.current?.close();
    rpcRef.current = client;
    client.onProgress = setProgress;
    client.onClose = () => {
      if (rpcRef.current === client) setStatus("Disconnected");
    };
    setStatus("Connecting…");
    setError("");
    try {
      await client.connect(RPC_URL);
      const nextConfig = await client.getConfig();
      if (rpcRef.current !== client) return;
      setConfig(nextConfig);
      setStatus("Connected");
    } catch (caught) {
      if (rpcRef.current !== client) return;
      setStatus("Offline");
      setError((caught as Error).message);
    }
  }, []);

  useEffect(() => {
    void connect();
    return () => rpcRef.current?.close();
  }, [connect]);

  useEffect(() => {
    if (!config) return;
    setWeightsDraft(config.WEIGHTS === null ? "" : config.WEIGHTS.join(", "));
    setParamsDraft(JSON.stringify(config.GBM_PARAMS, null, 2));
    setGridDraft(JSON.stringify(config.GBM_PARAM_GRID, null, 2));
  }, [config]);

  useEffect(() => {
    if (!numClients) return;
    setNodes([
      {
        id: "server",
        type: "server",
        position: { x: 540, y: 240 },
        data: { label: "Server", detail: "FedAvg aggregation" },
      },
      ...Array.from({ length: numClients }, (_, clientId) => ({
        id: `client-${clientId}`,
        type: "client",
        position: { x: 40, y: 40 + clientId * 110 },
        data: { label: `Client ${clientId}`, detail: "HistGradientBoosting", connected: false },
      })),
    ]);
    setEdges([]);
  }, [numClients]);

  const activeIds = useMemo(
    () =>
      edges
        .filter((edge) => edge.target === "server")
        .map((edge) => Number(edge.source.replace("client-", "")))
        .filter((id) => Number.isInteger(id))
        .sort((a, b) => a - b),
    [edges],
  );

  const flowNodes = useMemo(
    () =>
      nodes.map((node) =>
        node.id.startsWith("client-")
          ? {
              ...node,
              data: {
                ...node.data,
                connected: activeIds.includes(Number(node.id.replace("client-", ""))),
              },
            }
          : node,
      ),
    [nodes, activeIds],
  );

  const onConnect = useCallback((connection: Connection) => {
    const source = connection.source ?? "";
    const target = connection.target ?? "";
    const fromClient = source.startsWith("client-");
    const fromServer = source === "server" && target.startsWith("client-");
    if ((fromClient && target !== "server") || (!fromClient && !fromServer)) return;
    const clientId = fromClient ? source : target;
    setEdges((current) => [
      ...current.filter((edge) => edge.source !== clientId),
      {
        id: `${clientId}-server`,
        source: clientId,
        target: "server",
        sourceHandle: "out",
        targetHandle: "in",
        animated: true,
        style: { stroke: "#38bdf8" },
      },
    ]);
  }, []);

  const update = (patch: Partial<ClientConfig>) => {
    setConfig((current) => (current ? { ...current, ...patch } : current));
  };

  const run = async () => {
    if (!config || !rpcRef.current) return;
    if (activeIds.length === 0) {
      setError("Connect at least one client to the server.");
      return;
    }
    try {
      const weights =
        weightsDraft.trim() === ""
          ? null
          : weightsDraft.split(",").map((value) => {
              const parsed = Number(value.trim());
              if (!Number.isFinite(parsed)) throw new Error("WEIGHTS must be comma-separated numbers");
              return parsed;
            });
      const nextConfig: ClientConfig = {
        ...config,
        WEIGHTS: weights,
        GBM_PARAMS: JSON.parse(paramsDraft) as Record<string, number>,
        GBM_PARAM_GRID: JSON.parse(gridDraft) as Record<string, number[]>,
      };
      setConfig(nextConfig);
      setRunning(true);
      setError("");
      setProgress(null);
      setReport(null);
      setReport(await rpcRef.current.run(nextConfig, activeIds));
    } catch (caught) {
      setError((caught as Error).message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="app">
      <main className="canvas">
        <header className="canvas-header">
          <div>
            <h1>Federated Learning Console</h1>
            <p>Connect a client node to the server to include it in the next run.</p>
          </div>
          <div className="header-actions">
            <span className={`status ${status.toLowerCase()}`}>{status}</span>
            <button onClick={() => void connect()}>Reconnect</button>
          </div>
        </header>
        <ReactFlow
          nodes={flowNodes}
          edges={edges}
          nodeTypes={nodeTypes}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={onConnect}
          fitView
        >
          <Background />
          <Controls />
          <MiniMap />
        </ReactFlow>
      </main>

      <aside className="sidebar">
        <section className="panel">
          <div className="panel-heading">
            <h2>Run</h2>
            <span>{activeIds.length} client(s) connected</span>
          </div>
          {error && <p className="error">{error}</p>}
          {progress && (
            <p className="progress">
              {progress.stage}: {progress.message}
            </p>
          )}
          <button className="primary" disabled={running || !config || activeIds.length === 0} onClick={() => void run()}>
            {running ? "Running…" : "Run federation"}
          </button>
        </section>

        <section className="panel">
          <h2>Parameters</h2>
          {!config && <p>Loading parameters…</p>}
          {config && (
            <div className="fields">
              <label>
                Num clients
                <input
                  type="number"
                  min={1}
                  value={config.NUM_CLIENTS}
                  onChange={(event) => update({ NUM_CLIENTS: Number(event.target.value) })}
                />
              </label>
              <label>
                Seed
                <input type="number" value={config.SEED} onChange={(event) => update({ SEED: Number(event.target.value) })} />
              </label>
              <label>
                Rounds
                <input
                  type="number"
                  min={1}
                  value={config.NUM_ROUNDS}
                  onChange={(event) => update({ NUM_ROUNDS: Number(event.target.value) })}
                />
              </label>
              <label>
                Threshold
                <input
                  type="number"
                  step={0.01}
                  value={config.GBM_THRESHOLD}
                  onChange={(event) => update({ GBM_THRESHOLD: Number(event.target.value) })}
                />
              </label>
              <label className="checkbox">
                <input
                  type="checkbox"
                  checked={config.OPTIMIZED}
                  onChange={(event) => update({ OPTIMIZED: event.target.checked })}
                />
                Local GridSearchCV
              </label>
              <label>
                Data path
                <input value={config.DATA} onChange={(event) => update({ DATA: event.target.value })} />
              </label>
              <label>
                Weights
                <input value={weightsDraft} onChange={(event) => setWeightsDraft(event.target.value)} placeholder="null or 0.2, 0.2" />
              </label>
              <label>
                GBM params
                <textarea rows={8} value={paramsDraft} onChange={(event) => setParamsDraft(event.target.value)} />
              </label>
              <label>
                GBM param grid
                <textarea rows={10} value={gridDraft} onChange={(event) => setGridDraft(event.target.value)} />
              </label>
            </div>
          )}
        </section>

        <section className="panel">
          <h2>Report</h2>
          {!report && <p>Run a federation to see metrics and charts.</p>}
          {report && (
            <div className="report">
              <div className="metric-grid">
                {Object.entries(report.comparison).map(([model, metrics]) => (
                  <div className="metric-card" key={model}>
                    <h3>{model}</h3>
                    <dl>
                      {Object.entries(metrics).map(([name, value]) => (
                        <div key={name}>
                          <dt>{name}</dt>
                          <dd>{value.toFixed(3)}</dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                ))}
              </div>
              {Object.entries(report.charts)
                .filter(([, source]) => source)
                .map(([name, source]) => (
                  <figure key={name}>
                    <figcaption>{name.replaceAll("_", " ")}</figcaption>
                    <img src={source ?? ""} alt={name} />
                  </figure>
                ))}
              <h3>Rounds</h3>
              <DataTable rows={report.history} />
              <h3>Clients</h3>
              <DataTable rows={report.clients} />
            </div>
          )}
        </section>
      </aside>
    </div>
  );
}
