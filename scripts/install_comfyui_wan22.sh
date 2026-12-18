#!/usr/bin/env bash
# Install ComfyUI + Wan2.2 (LOCAL, open-source photoreal video) in its OWN venv.
# Does NOT touch shared Ollama/system/GPU jobs. NOT verified output. Idle window.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT/backends/ComfyUI"
cd "$REPO"

[ -d "$REPO/.venv" ] || python3 -m venv "$REPO/.venv"
# shellcheck disable=SC1091
. "$REPO/.venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio            # match CUDA; verify torch.cuda.is_available()
python -m pip install -r requirements.txt
python -m pip install huggingface_hub

# Wan2.2 weights. Pick ONE variant; place per ComfyUI model folders; ~GBs; NOT verified.
#   TI2V-5B (text/image-to-video, smaller):   Wan-AI/Wan2.2-TI2V-5B
#   T2V-A14B (text-to-video MoE 14B):         Wan-AI/Wan2.2-T2V-A14B
#   I2V-A14B (image-to-video MoE 14B):        Wan-AI/Wan2.2-I2V-A14B
WAN_MODEL="${WAN_MODEL:-Wan-AI/Wan2.2-TI2V-5B}"
hf download "$WAN_MODEL" --local-dir "$REPO/models/Wan2.2" || true

echo "Installed ComfyUI in $REPO/.venv ; Wan2.2 -> $REPO/models/Wan2.2 ($WAN_MODEL)"
echo "ComfyUI recent versions have native Wan support; verify model paths + a Wan2.2 workflow."
echo "Run ComfyUI:  scripts/gpu_guard.sh <gpu> <min_free_mib> <max_util> -- .venv/bin/python main.py --listen 127.0.0.1"
echo "Nothing was rendered; output not verified; shared-GPU caution."
