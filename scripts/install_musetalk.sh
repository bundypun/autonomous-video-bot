#!/usr/bin/env bash
# Install MuseTalk (LOCAL, open-source lip-sync) in its OWN venv + download weights.
# Does NOT touch shared Ollama/system/GPU jobs. NOT verified output. Idle window.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT/backends/MuseTalk"
cd "$REPO"

[ -d "$REPO/.venv" ] || python3 -m venv "$REPO/.venv"
# shellcheck disable=SC1091
. "$REPO/.venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio            # match CUDA; verify torch.cuda.is_available()
python -m pip install -r requirements.txt
python -m pip install "huggingface_hub[cli]" gdown huggingface_hub

# MuseTalk ships its own weight downloader. It pulls MuseTalk V1.0 + V1.5, sd-vae,
# whisper-tiny, DWPose, SyncNet, face-parse-bisent. It uses HF_ENDPOINT=https://hf-mirror.com
# + gdown for a Google-Drive file. Review it before running on a shared box.
# NOTE: this harness has `hf`; upstream script calls `huggingface-cli` (deprecated alias).
# HF_ENDPOINT=https://hf-mirror.com bash "$REPO/download_weights.sh"

echo "Installed MuseTalk in $REPO/.venv"
echo "Review + run: HF_ENDPOINT=https://hf-mirror.com bash $REPO/download_weights.sh   (weights ~GBs; NOT verified output)"
echo "Shared GPU: run inference via scripts/gpu_guard.sh. Nothing was rendered."
