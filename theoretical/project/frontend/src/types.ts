export interface ClientConfig {
  NUM_CLIENTS: number;
  WEIGHTS: number[] | null;
  SEED: number;
  NUM_ROUNDS: number;
  OPTIMIZED: boolean;
  DATA: string;
  GBM_PARAMS: Record<string, number>;
  GBM_PARAM_GRID: Record<string, number[]>;
  GBM_THRESHOLD: number;
  CLIENT_PARAMS?: Record<string, Record<string, number>>;
  CLIENT_OPTIMIZED?: Record<string, boolean>;
}

export interface ClientRow {
  client: number;
  rows: number;
  share: number;
  "<=50K": number;
  ">50K": number;
  connected: boolean;
  best_params: Record<string, number> | null;
  best_score: number | null;
}

export interface HistoryRow {
  round: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
}

export interface Report {
  config: ClientConfig;
  weights: number[];
  clients: ClientRow[];
  history: HistoryRow[];
  comparison: Record<string, Record<string, number>>;
  charts: Record<string, string | null>;
}
