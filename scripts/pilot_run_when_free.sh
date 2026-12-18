#!/usr/bin/env bash
# Wait for the chosen shared GPU to be genuinely idle, then render the pilot
# through scripts/gpu_guard.sh. Never kills or resets anything; other users'
# jobs are left untouched.
#
# Usage: pilot_run_when_free.sh [gpu_index] [min_free_mib] [max_util_pct]
# Logs:  output/wangp_pilot_photo_01/render_runner.log
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU="${1:-1}"
MIN_FREE="${2:-30000}"
MAX_UTIL="${3:-45}"
WORK="$ROOT/output/wangp_pilot_photo_01"
LOG="$WORK/render_runner.log"
mkdir -p "$WORK"

echo "[runner] $(date -Is) waiting for GPU $GPU (free>=${MIN_FREE}MiB, util<=${MAX_UTIL}% over 3 samples)" | tee -a "$LOG"

idle_strikes=0
while true; do
  read -r FREE UTIL < <(nvidia-smi -i "$GPU" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | tr ',' ' ')
  if [ "${FREE:-0}" -ge "$MIN_FREE" ] && [ "${UTIL:-100}" -le "$MAX_UTIL" ]; then
    idle_strikes=$((idle_strikes + 1))
  else
    idle_strikes=0
  fi
  echo "[runner] $(date -Is) gpu=$GPU free=${FREE}MiB util=${UTIL}% strikes=$idle_strikes" >> "$LOG"
  if [ "$idle_strikes" -ge 3 ]; then
    echo "[runner] $(date -Is) GPU $GPU idle; starting render" | tee -a "$LOG"
    exec "$ROOT/scripts/gpu_guard.sh" "$GPU" "$MIN_FREE" 60 -- \
      env WAN_GPU="$GPU" "$ROOT/backends/WanGP/env_venv/bin/python" \
      "$ROOT/scripts/wangp_pilot_render.py" --steps 30 >> "$LOG" 2>&1
  fi
  sleep 120
done
