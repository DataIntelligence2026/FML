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
import type { ClientConfig, ClientRow, Report } from "./types";

const RPC_URL = "ws://127.0.0.1:8765";

type Params = Record<string, number>;

interface ClientSettings {
  params: Params;
  useServerParams: boolean;
  optimized: boolean;
}

interface Overview {
  rows: number;
  share: number;
  low: number;
  high: number;
}

interface FlowNodeData extends Record<string, unknown> {
  label: string;
  detail: string;
  connected?: boolean;
  dataPath?: string;
  params?: Params;
  useServerParams?: boolean;
  optimized?: boolean;
  overview?: Overview | null;
  best?: { params: Params | null; score: number | null } | null;
  onParamChange?: (key: string, value: number) => void;
  onToggleServerParams?: (value: boolean) => void;
  onToggleOptimized?: (value: boolean) => void;
  onDisconnect?: () => void;
}

function ParamInputs({
  params,
  disabled,
  onChange,
}: {
  params: Params;
  disabled?: boolean;
  onChange: (key: string, value: number) => void;
}) {
  return (
    <div className="param-grid">
      {Object.entries(params).map(([key, value]) => (
        <label key={key}>
          <span>{key}</span>
          <input
            type="number"
            step="any"
            value={value}
            disabled={disabled}
            onChange={(event) => onChange(key, Number(event.target.value))}
          />
        </label>
      ))}
    </div>
  );
}

function OverviewView({ overview }: { overview?: Overview | null }) {
  if (!overview) return <span className="node-hint">No run yet</span>;
  return (
    <dl className="node-overview">
      <div>
        <dt>rows</dt>
        <dd>{overview.rows}</dd>
      </div>
      <div>
        <dt>share</dt>
        <dd>{(overview.share * 100).toFixed(1)}%</dd>
      </div>
      <div>
        <dt>&lt;=50K</dt>
        <dd>{overview.low}</dd>
      </div>
      <div>
        <dt>&gt;50K</dt>
        <dd>{overview.high}</dd>
      </div>
    </dl>
  );
}

function ServerNode({ data }: NodeProps) {
  const node = data as FlowNodeData;
  return (
    <div className="flow-node server-node">
      <Handle id="in" type="target" position={Position.Left} />
      <strong>{node.label}</strong>
      <span>{node.detail}</span>
      {node.dataPath && <span className="node-meta">{node.dataPath}</span>}
      {node.params && node.onParamChange && <ParamInputs params={node.params} onChange={node.onParamChange} />}
      <OverviewView overview={node.overview} />
    </div>
  );
}

function ClientNode({ data }: NodeProps) {
  const node = data as FlowNodeData;
  return (
    <div className={`flow-node client-node ${node.connected ? "connected" : ""}`}>
      <Handle id="out" type="source" position={Position.Right} />
      <div className="node-head">
        <strong>{node.label}</strong>
        {node.connected ? <span className="badge">federated</span> : <span>{node.detail}</span>}
        {node.connected && node.onDisconnect && (
          <button className="node-remove" onClick={node.onDisconnect}>
            Remove
          </button>
        )}
      </div>
      {node.params && node.onParamChange && (
        <>
          <label className="checkbox small">
            <input
              type="checkbox"
              checked={Boolean(node.useServerParams)}
              onChange={(event) => node.onToggleServerParams?.(event.target.checked)}
            />
            Use server hyperparameters
          </label>
          <ParamInputs
            params={node.params}
            disabled={Boolean(node.useServerParams)}
            onChange={node.onParamChange}
          />
          <label className="checkbox small">
            <input
              type="checkbox"
              checked={Boolean(node.optimized)}
              onChange={(event) => node.onToggleOptimized?.(event.target.checked)}
            />
            Optimized (Grid Search)
          </label>
        </>
      )}
      <OverviewView overview={node.overview} />
      {node.best && (node.best.params || node.best.score !== null) && (
        <span className="node-best">best score: {node.best.score?.toFixed(3) ?? "-"}</span>
      )}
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
  const configLoaded = useRef(false);
  const [status, setStatus] = useState("Connecting…");
  const [error, setError] = useState("");
  const [config, setConfig] = useState<ClientConfig | null>(null);
  const [gridDraft, setGridDraft] = useState("{}");
  const [clientSettings, setClientSettings] = useState<Record<number, ClientSettings>>({});
  const [weights, setWeights] = useState<Record<number, number>>({});
  const [sidebarView, setSidebarView] = useState<"parameters" | "report">("parameters");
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
    if (!config || configLoaded.current) return;
    configLoaded.current = true;
    setGridDraft(JSON.stringify(config.GBM_PARAM_GRID, null, 2));
  }, [config]);

  useEffect(() => {
    if (!config || !numClients) return;
    const base = config.GBM_PARAMS;
    const optimized = config.OPTIMIZED;
    setClientSettings(() => {
      const next: Record<number, ClientSettings> = {};
      for (let id = 0; id < numClients; id++) {
        next[id] = { params: { ...base }, useServerParams: true, optimized };
      }
      return next;
    });
  }, [numClients]);

  useEffect(() => {
    if (!numClients) return;
    setNodes([
      {
        id: "server",
        type: "server",
        position: { x: 760, y: 300 },
        data: { label: "Server", detail: "Simple + weighted mean" },
      },
      ...Array.from({ length: numClients }, (_, clientId) => ({
        id: `client-${clientId}`,
        type: "client",
        position: { x: 40, y: 40 + clientId * 320 },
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

  useEffect(() => {
    setWeights((current) => {
      const next = { ...current };
      let changed = false;
      for (const id of activeIds) {
        if (!(id in next)) {
          next[id] = 1;
          changed = true;
        }
      }
      return changed ? next : current;
    });
  }, [activeIds]);

  const update = useCallback((patch: Partial<ClientConfig>) => {
    setConfig((current) => (current ? { ...current, ...patch } : current));
  }, []);

  const updateServerParam = useCallback((key: string, value: number) => {
    setConfig((current) =>
      current ? { ...current, GBM_PARAMS: { ...current.GBM_PARAMS, [key]: value } } : current,
    );
  }, []);

  const updateClientParam = useCallback((id: number, key: string, value: number) => {
    setClientSettings((current) => {
      const settings = current[id];
      if (!settings) return current;
      return { ...current, [id]: { ...settings, params: { ...settings.params, [key]: value } } };
    });
  }, []);

  const updateClientSetting = useCallback((id: number, patch: Partial<ClientSettings>) => {
    setClientSettings((current) =>
      current[id] ? { ...current, [id]: { ...current[id], ...patch } } : current,
    );
  }, []);

  const serverOverview = useMemo<Overview | null>(() => {
    if (!report) return null;
    return {
      rows: report.clients.reduce((sum, row) => sum + row.rows, 0),
      share: 1,
      low: report.clients.reduce((sum, row) => sum + row["<=50K"], 0),
      high: report.clients.reduce((sum, row) => sum + row[">50K"], 0),
    };
  }, [report]);

  const clientRows = useMemo(() => {
    const map = new Map<number, ClientRow>();
    report?.clients.forEach((row) => map.set(row.client, row));
    return map;
  }, [report]);

  const flowNodes = useMemo(
    () =>
      nodes.map((node) => {
        if (node.id === "server") {
          return {
            ...node,
            data: {
              ...node.data,
              dataPath: config?.DATA ?? "",
              params: config?.GBM_PARAMS ?? {},
              overview: serverOverview,
              onParamChange: updateServerParam,
            },
          };
        }
        const id = Number(node.id.replace("client-", ""));
        const settings = clientSettings[id];
        const row = clientRows.get(id);
        const params = settings && !settings.useServerParams ? settings.params : config?.GBM_PARAMS ?? {};
        return {
          ...node,
          data: {
            ...node.data,
            connected: activeIds.includes(id),
            params,
            useServerParams: settings?.useServerParams ?? true,
            optimized: settings?.optimized ?? false,
            overview: row
              ? { rows: row.rows, share: row.share, low: row["<=50K"], high: row[">50K"] }
              : null,
            best: row ? { params: row.best_params, score: row.best_score } : null,
            onParamChange: (key: string, value: number) => updateClientParam(id, key, value),
            onToggleServerParams: (value: boolean) => updateClientSetting(id, { useServerParams: value }),
            onToggleOptimized: (value: boolean) => updateClientSetting(id, { optimized: value }),
            onDisconnect: () => setEdges((current) => current.filter((edge) => edge.source !== node.id)),
          },
        };
      }),
    [nodes, activeIds, clientSettings, config, serverOverview, clientRows, updateServerParam, updateClientParam, updateClientSetting],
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

  const onEdgesDelete = useCallback((deleted: Edge[]) => {
    const ids = new Set(deleted.map((edge) => edge.id));
    setEdges((current) => current.filter((edge) => !ids.has(edge.id)));
  }, []);

  const run = async () => {
    if (!config || !rpcRef.current) return;
    if (activeIds.length === 0) {
      setError("Connect at least one client to the server.");
      return;
    }
    try {
      const weightsList = activeIds.map((id) => {
        const value = weights[id] ?? 1;
        if (!Number.isFinite(value) || value <= 0) {
          throw new Error(`Client ${id} weight must be a positive number`);
        }
        return value;
      });
      const clientParams: Record<string, Params> = {};
      const clientOptimized: Record<string, boolean> = {};
      for (const id of activeIds) {
        const settings = clientSettings[id];
        clientParams[String(id)] = settings && !settings.useServerParams ? settings.params : config.GBM_PARAMS;
        clientOptimized[String(id)] = settings?.optimized ?? config.OPTIMIZED;
      }
      const nextConfig: ClientConfig = {
        ...config,
        WEIGHTS: weightsList,
        GBM_PARAM_GRID: JSON.parse(gridDraft) as Record<string, number[]>,
        CLIENT_PARAMS: clientParams,
        CLIENT_OPTIMIZED: clientOptimized,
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
          onEdgesDelete={onEdgesDelete}
          onConnect={onConnect}
          deleteKeyCode={["Backspace", "Delete"]}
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

        <div className="tabs" role="tablist">
          <button
            role="tab"
            aria-selected={sidebarView === "parameters"}
            className={sidebarView === "parameters" ? "tab active" : "tab"}
            onClick={() => setSidebarView("parameters")}
          >
            Parameters
          </button>
          <button
            role="tab"
            aria-selected={sidebarView === "report"}
            className={sidebarView === "report" ? "tab active" : "tab"}
            disabled={!report}
            onClick={() => setSidebarView("report")}
          >
            Report
          </button>
        </div>

        {sidebarView === "report" ? (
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
        ) : (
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
                <label>
                  Data path
                  <input value={config.DATA} onChange={(event) => update({ DATA: event.target.value })} />
                </label>

                <h3>Client weights</h3>
                {activeIds.length === 0 ? (
                  <p className="hint">Connect a client to set its weight.</p>
                ) : (
                  activeIds.map((id) => (
                    <label key={id}>
                      Client {id}:
                      <input
                        type="number"
                        min={0}
                        step="any"
                        value={weights[id] ?? 1}
                        onChange={(event) =>
                          setWeights((current) => ({ ...current, [id]: Number(event.target.value) }))
                        }
                      />
                    </label>
                  ))
                )}

                <label>
                  GBM param grid
                  <textarea rows={10} value={gridDraft} onChange={(event) => setGridDraft(event.target.value)} />
                </label>
              </div>
            )}
          </section>
        )}
      </aside>
    </div>
  );
}
