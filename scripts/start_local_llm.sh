#!/usr/bin/env bash
# Start the user-local Ollama server on 127.0.0.1:11435.
# CPU-only by default (safe while GPU 0 renders); no system service, no sudo.
set -euo pipefail

OLLAMA_BIN="${OLLAMA_BIN:-$HOME/.local/opt/ollama/bin/ollama}"
OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11435}"
OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/.local/share/ollama/models}"
LOG="${OLLAMA_LOG:-$HOME/.local/share/ollama/serve.log}"

mkdir -p "$OLLAMA_MODELS" "$(dirname "$LOG")"

if curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
  echo "ollama already running at http://$OLLAMA_HOST"
  exit 0
fi

if [ ! -x "$OLLAMA_BIN" ]; then
  echo "missing ollama binary: $OLLAMA_BIN" >&2
  exit 1
fi

export OLLAMA_HOST OLLAMA_MODELS
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-10m}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}"
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-65536}"

# CPU-only: keep both GPUs invisible to this server so video renders on GPU 0
# and the other user's GPU 1 are never touched. CUDA_VISIBLE_DEVICES alone is
# not enough on Ollama 0.40: its Vulkan runner still enumerates both GPUs.
export CUDA_VISIBLE_DEVICES=""
export OLLAMA_VULKAN="false"
export OLLAMA_LLM_LIBRARY="cpu"

nohup "$OLLAMA_BIN" serve >>"$LOG" 2>&1 &
echo $! > "$HOME/.local/share/ollama/serve.pid"

for _ in $(seq 1 60); do
  if curl -sf "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
    echo "ollama ready at http://$OLLAMA_HOST (pid $(cat "$HOME/.local/share/ollama/serve.pid"))"
    exit 0
  fi
  sleep 1
done

echo "ollama did not become ready; see $LOG" >&2
exit 1
