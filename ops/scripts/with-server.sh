#!/usr/bin/env bash
# Start the stub server, wait until it accepts connections, run a command, then stop the server.
#   with-server.sh <port> [server args...] -- <command...>
set -euo pipefail

port="$1"; shift
server_args=()
while [[ $# -gt 0 && "$1" != "--" ]]; do server_args+=("$1"); shift; done
[[ "${1:-}" == "--" ]] || { echo "usage: with-server.sh <port> [server args...] -- <command...>" >&2; exit 64; }
shift

here="$(cd "$(dirname "$0")" && pwd)"
log="$(mktemp -t synapse-stub.XXXXXX)"
python3 "$here/../stub-api/server.py" --port "$port" ${server_args[@]+"${server_args[@]}"} >"$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; rm -f "$log"' EXIT

for _ in $(seq 1 50); do
  if curl -s -o /dev/null "http://127.0.0.1:$port/healthz"; then break; fi
  if ! kill -0 "$pid" 2>/dev/null; then echo "stub server exited early:" >&2; cat "$log" >&2; exit 1; fi
  sleep 0.1
done

"$@"
