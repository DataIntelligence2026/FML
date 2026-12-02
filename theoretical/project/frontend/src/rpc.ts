import type { ClientConfig, Report } from "./types";

export interface Progress {
  requestId?: number;
  stage: string;
  message: string;
}

interface Pending {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
}

export class RpcClient {
  private socket: WebSocket | null = null;
  private pending = new Map<number, Pending>();
  private nextId = 0;

  onProgress?: (progress: Progress) => void;
  onClose?: () => void;

  connect(url: string): Promise<void> {
    return new Promise((resolve, reject) => {
      const socket = new WebSocket(url);
      this.socket = socket;
      socket.onopen = () => resolve();
      socket.onerror = () => reject(new Error("WebSocket connection failed"));
      socket.onclose = () => {
        this.socket = null;
        this.pending.forEach(({ reject: fail }) => fail(new Error("RPC disconnected")));
        this.pending.clear();
        this.onClose?.();
      };
      socket.onmessage = (event) => {
        let message: Record<string, unknown>;
        try {
          message = JSON.parse(String(event.data)) as Record<string, unknown>;
        } catch {
          return;
        }
        if (message.method === "progress") {
          this.onProgress?.(message.params as Progress);
          return;
        }
        const id = message.id as number;
        const entry = this.pending.get(id);
        if (!entry) return;
        this.pending.delete(id);
        if (message.error) {
          entry.reject(new Error(String((message.error as { message: string }).message)));
        } else {
          entry.resolve(message.result);
        }
      };
    });
  }

  call<T>(method: string, params: Record<string, unknown>): Promise<T> {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error("RPC is not connected"));
    }
    const id = ++this.nextId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, {
        resolve: (value) => resolve(value as T),
        reject,
      });
      this.socket?.send(JSON.stringify({ jsonrpc: "2.0", id, method, params }));
    });
  }

  getConfig(): Promise<ClientConfig> {
    return this.call<ClientConfig>("get_config", {});
  }

  run(config: ClientConfig, activeClientIds: number[]): Promise<Report> {
    return this.call<Report>("run", { config, activeClientIds });
  }

  close(): void {
    this.socket?.close();
  }
}
