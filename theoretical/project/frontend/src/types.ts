export type FederationMode = "mlp_fedavg" | "gbm_tree_merge";

export interface ClientConfig {
  NUM_CLIENTS: number;
  WEIGHTS: number[] | null;
  SEED: number;
  NUM_ROUNDS: number;
  FEDERATION_MODE: FederationMode;
  TRAIN_DATA: string | null;
  TEST_DATA: string | null;
  CLIENT_DATA?: Record<string, string> | null;
  POSITIVE_WEIGHTS?: number[] | null;
  MLP_HIDDEN_SIZES: number[];
  MLP_DROPOUT: number;
  LOCAL_EPOCHS: number;
  BATCH_SIZE: number;
  LEARNING_RATE: number;
  THRESHOLD: number;
  GBM_PARAMS: Record<string, number>;
  GBM_PARAM_GRID: Record<string, number[]>;
  GBM_OPTIMIZED: boolean;
  GBM_THRESHOLD: number;
  CLIENT_PARAMS?: Record<string, Record<string, number>> | null;
  CLIENT_OPTIMIZED?: Record<string, boolean> | null;
  CLIENT_USE_SERVER_PARAMS?: Record<string, boolean> | null;
}

export interface GBMSearch {
  optimized: boolean;
  best_params: Record<string, number> | null;
  best_score: number | null;
}

export interface ClientRow {
  client: number;
  rows: number;
  share: number;
  "<=50K": number;
  ">50K": number;
  connected: boolean;
  params_source?: "server" | "local";
  optimized?: boolean;
  best_params?: Record<string, number> | null;
  best_score?: number | null;
}

export interface TreeMerge {
  enabled: boolean;
  num_trees: number;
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
  gbm_search: GBMSearch;
  tree_merge?: TreeMerge;
  charts: Record<string, string | null>;
}
