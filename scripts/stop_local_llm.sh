#!/usr/bin/env bash
# Stop the user-local Ollama server started by scripts/start_local_llm.sh.
# Never touches any other Ollama service; only uses our own pid file.
set -euo pipefail

PIDFILE="${HOME}/.local/share/ollama/serve.pid"
if [ ! -f "$PIDFILE" ]; then
  echo "no pid file: $PIDFILE"
  exit 0
fi
pid="$(cat "$PIDFILE")"
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
  kill "$pid"
  for _ in $(seq 1 20); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
  done
  echo "stopped local ollama pid $pid"
else
  echo "pid $pid not running"
fi
rm -f "$PIDFILE"
