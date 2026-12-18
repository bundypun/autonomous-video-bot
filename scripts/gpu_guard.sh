#!/usr/bin/env bash
# gpu_guard.sh — refuse to start heavy work if a SHARED GPU isn't free enough.
# Does NOT kill anyone, reset, restart, or otherwise disturb other users' jobs.
#
# Usage:
#   gpu_guard.sh <gpu_index> <min_free_mib> <max_util_pct> -- <cmd> [args...]
# Example:
#   gpu_guard.sh 0 24000 80 -- .venv/bin/python render.py
#
# It re-checks nvidia-smi immediately before exec, pins CUDA_VISIBLE_DEVICES to
# just your chosen GPU for THIS process only, and runs at low CPU priority (nice).
set -euo pipefail

GPU="${1:?usage: gpu_guard.sh <gpu_index> <min_free_mib> <max_util_pct> -- <cmd...>}"
MIN_FREE_MIB="${2:?min_free_mib}"
MAX_UTIL="${3:?max_util_pct}"
shift 3 || true
[ "${1:-}" = "--" ] && shift || true

if [ "$#" -eq 0 ]; then
  echo "gpu_guard: no command given after --" >&2
  exit 2
fi

read -r FREE UTIL < <(
  nvidia-smi -i "$GPU" --query-gpu=memory.free,utilization.gpu \
    --format=csv,noheader,nounits | awk -F',' '{gsub(/ /,""); print $1, $2}'
)

echo "gpu_guard: GPU $GPU free=${FREE}MiB util=${UTIL}% (require free>=${MIN_FREE_MIB}MiB, util<=${MAX_UTIL}%)"

if [ "${FREE:-0}" -lt "$MIN_FREE_MIB" ]; then
  echo "gpu_guard: REFUSING — not enough free VRAM on shared GPU $GPU." >&2
  echo "gpu_guard: nothing was run; no one else is disturbed. Retry when idle," >&2
  echo "gpu_guard: use a smaller local model, use CPU (num_gpu=0 / no CUDA_VISIBLE_DEVICES)," >&2
  echo "gpu_guard: or coordinate timing with the GPU's owner. Not pressuring anyone." >&2
  exit 3
fi

if [ "${UTIL:-100}" -gt "$MAX_UTIL" ]; then
  echo "gpu_guard: REFUSING — GPU $GPU is busy (util ${UTIL}% > ${MAX_UTIL}%)." >&2
  echo "gpu_guard: schedule for an idle window; do not disrupt other users. Nothing was run." >&2
  exit 4
fi

exec env CUDA_VISIBLE_DEVICES="$GPU" CUDA_DEVICE_ORDER=PCI_BUS_ID nice -n 19 "$@"
