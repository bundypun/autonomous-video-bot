#!/usr/bin/env bash
# gpu_status.sh — read-only snapshot for shared-GPU coordination. Changes nothing.
set -euo pipefail

echo "== GPUs =="
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory \
  --format=csv

echo
echo "== Compute apps (who is using what; do NOT kill) =="
nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory --format=csv || true

echo
echo "== My local Ollama (this session) =="
ollama ps 2>/dev/null || true

echo
echo "== My project VRAM cleanup (safe; only MY models) =="
echo "  ollama stop qwen2.5:32b ; ollama stop llava   # unload MY loaded models"
echo "  # or per-request: num_gpu=0 (CPU) / keep_alive=0s in OllamaClient"
