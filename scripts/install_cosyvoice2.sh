#!/usr/bin/env bash
# Install CosyVoice2 (LOCAL, open-source) in its OWN venv. Does NOT touch shared
# Ollama, system Python, or any GPU job. Run in an idle/scheduled window.
#
# Cantonese: CosyVoice uses cross-lingual tag <|yue|> (see backends/CosyVoice/example.py
# + tokenizer "yue"->"cantonese"); Mandarin <|zh|>; English <|en|>. Cantonese
# "great voiceover" output is NOT verified; a reference voice clip is required.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT/backends/CosyVoice"
cd "$REPO"

[ -d "$REPO/.venv" ] || python3 -m venv "$REPO/.venv"
# shellcheck disable=SC1091
. "$REPO/.venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install huggingface_hub

# PyTorch CUDA: pick a wheel matching THIS machine's CUDA + your shared-GPU policy.
# Driver here is CUDA 13.0; verify which torch wheel installs on this shared box.
#   python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
# Then VERIFY:  python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
python -m pip install torch torchvision torchaudio            # adjust index-url if needed
python -m pip install -r requirements.txt

# Weights (no GPU needed to download; ~GBs; disk ~202G free; NOT auto-run output)
hf download FunAudioLLM/CosyVoice2-0.5B --local-dir pretrained_models/CosyVoice2-0.5B
# optional resource per README:
# hf download FunAudioLLM/CosyVoice-ttsfrd --local-dir pretrained_models/CosyVoice-ttsfrd
# current main also offers Fun-CosyVoice3 (dialects incl. Guangdong; NOT verified for Cantonese quality):
# hf download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --local-dir pretrained_models/Fun-CosyVoice3-0.5B-2512

echo "Installed CosyVoice in $REPO/.venv ; weights in $REPO/pretrained_models/CosyVoice2-0.5B"
echo "Shared GPU: run inference via scripts/gpu_guard.sh; this script did NOT verify any audio output."
