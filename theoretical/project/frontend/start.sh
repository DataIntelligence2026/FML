#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
repo_root=$(git rev-parse --show-toplevel)
python_bin=${PYTHON_BIN:-"${VIRTUAL_ENV:-$repo_root/venv}/bin/python"}
if [[ ! -x "$python_bin" ]]; then
  python_bin="$repo_root/.venv-sim/bin/python"
fi
if [[ ! -x "$python_bin" ]]; then
  python_bin="$repo_root/.venv/bin/python"
fi
if [[ ! -x "$python_bin" ]]; then
  echo "No project Python environment found. Set PYTHON_BIN to a Python with the requirements installed." >&2
  exit 1
fi

if [[ ! -d node_modules ]]; then
  npm ci
fi

rpc_pid=
vite_pid=
cleanup() {
  [[ -z "$vite_pid" ]] || kill "$vite_pid" 2>/dev/null || true
  [[ -z "$rpc_pid" ]] || kill "$rpc_pid" 2>/dev/null || true
  [[ -z "$vite_pid" ]] || wait "$vite_pid" 2>/dev/null || true
  [[ -z "$rpc_pid" ]] || wait "$rpc_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$python_bin" server/federated_rpc.py &
rpc_pid=$!
"$python_bin" - <<'PY'
import socket
import time

for _ in range(100):
    try:
        with socket.create_connection(("127.0.0.1", 8765), timeout=0.2):
            break
    except OSError:
        time.sleep(0.1)
else:
    raise SystemExit("RPC did not start on 127.0.0.1:8765")
PY
kill -0 "$rpc_pid"

./node_modules/.bin/vite --host 127.0.0.1 --strictPort &
vite_pid=$!
echo "Frontend: http://127.0.0.1:5173/"

while kill -0 "$rpc_pid" 2>/dev/null && kill -0 "$vite_pid" 2>/dev/null; do
  sleep 1
done
echo "Frontend or RPC process stopped." >&2
exit 1
