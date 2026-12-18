# Autonomous Local Video Bot — **honest status**

A **local-first** Telegram bot scaffold. **No cloud LLM tokens.** (Transport to
Telegram still needs internet; all *models* run locally.)

## What is REAL and verified vs. what is BLOCKED

**REAL (verified, runnable today):**
- Telegram photo intake (`python-telegram-bot`), allowlist, secret-safe.
- **Local Ollama vision** story analysis → strict JSON.
- **Local video generation** — official `Wan2.2` repo + `Wan2.2-TI2V-5B`
  weights, rendered locally on GPU (`scripts/render_video_tasks.py`).
- **Local voiceover TTS** — Piper (EN/ZH) + sherpa-onnx VITS (Cantonese),
  all offline (`scripts/add_voiceover.py`).
- **Delivered:** 7 per-photo story shorts × 3 languages, 3 combined story films,
  a 45 s director's cut × 3 languages, and the earlier per-photo clips.
  See `output/video_tasks/story_videos_summary.json`.
- Synthetic characters only; **no cloning real people**; the source photos
  were used for story, not face animation.

**STILL BLOCKED / NOT DONE (honest, not faked, no cloud fallback):**
- **Lip-sync** — MuseTalk weights not installed; narration is not mouth-synced.
- **Western-face English re-render** — EN currently shares Chinese-face visuals.
- **Pro-grade 60 s+ film** — clips are 3.4 s, 5B model, best-effort.
- **Telegram send** — `.env` absent; bot not running; token must be rotated.

**No output is faked; every file under `output/` is a real local render.**

## Honest scope: "all tokens local"

LLM tokens are local via **Ollama** (`http://127.0.0.1:11434`). But:
- Telegram **transport** uses Telegram's servers (needs internet).
- **Video + lip-sync + voiceover** are separate local engines — none installed.
- The only OpenCode video/image models are **cloud**; this project does **not** use them.
- **Cantonese local voiceover is a known quality gap.**

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill TELEGRAM_BOT_TOKEN + TELEGRAM_ALLOWED_CHAT_ID
# start Ollama:  ollama serve   (models already local; nothing cloud)
ollama pull llava             # vision (already installed here)
ollama pull qwen2.5:32b       # script LLM (already installed here; non-thinking, strict JSON)
```

## Run

```bash
# verify real parts WITHOUT Telegram (uses a frame from your reference video):
python smoke_test_local.py

# run the bot (needs TELEGRAM_BOT_TOKEN; local-only LLM):
python bot.py
# send the bot a photo; it replies with story + 3-language script + honest status.
```

## Open-source local backends you can now install (download permitted)

> This project does **not** claim these are installed or verified. Review each
> project's license + hardware needs. **Shared PC:** don't disrupt other users'
> GPU jobs; use your own venv; choose a free/scheduled GPU. ~202 GB free disk here.

**Video generation (local, photoreal):**
- ComfyUI + **Wan2.2** — https://github.com/comfyanonymous/ComfyUI
- **HunyuanVideo** — https://github.com/Tencent-Hunyuan/HunyuanVideo
- **LTX-Video** — https://github.com/Lightricks/LTX-Video
- **CogVideoX** — https://github.com/THUDM/CogVideo
- **Stable Video Diffusion** — https://github.com/Stability-AI/generative-models

**Lip-sync (local):**
- **MuseTalk** — https://github.com/TMElyralab/MuseTalk
- **LatentSync** — https://github.com/bytedance/LatentSync
- **Wav2Lip** — https://github.com/Rudrabha/Wav2Lip
- **SadTalker** — https://github.com/OpenTalker/SadTalker

**Voiceover TTS (local; Cantonese):**
- **CosyVoice2** (Mandarin + **Cantonese** + English) — https://github.com/FunAudioLLM/CosyVoice
- **GPT-SoVITS** (fine-tune **Cantonese** + Mandarin + EN) — https://github.com/RVC-Boss/GPT-SoVITS
- **Piper** (Mandarin; not Cantonese) — https://github.com/rhasspy/piper
- **espeak-ng** (robotic; `yue` Cantonese) — https://github.com/espeak-ng/espeak-ng

Implement `adapters.video.VideoBackend`, `adapters.tts.TTSBackend`,
`adapters.lipsync.LipSyncBackend`, then wire them in `pipeline.run_full`.
**`assemble.concat_and_mux` already assembles real outputs once they exist.**

## Security
- Token from env `.env`; `.env` git-ignored; **never committed; never logged; never echoed**.
- **Rotate/revoke** the token after testing. You said your previous token was revoked.
- Set `TELEGRAM_ALLOWED_CHAT_ID` to only your chat. Restrict bot filesystem access.
- Don't paste secrets in chat. Shared machine: mind other users' data/access.

## Ethics / safety
Synthetic adults only; **no real-identifiable-person cloning** without consent;
no minors; no non-consensual deepfakes / impersonation / scams / defamation;
no deceptive "real" output; **mark AI-generated**; photo used for **story**, not
identity. Keep humans able to see/correct/stop.

## Shared GPU note / coordination (option #4)
This PC is shared. Both A6000s (48 GB) are typically **100% utilized by other
users** (other users' venvs/conda, `/isaac-sim`, and the shared `ollama` server
which may be used by others). Local video-gen + lip-sync + TTS need free VRAM +
compute. **Coordination ≠ taking compute.**

Principles (matches shared-resource fairness):
- **Don't disrupt anyone.** Never `kill`, `nvidia-smi -r`, restart shared
  `ollama serve`, or reconfigure global GPU env. Never pressure another user or
  their agent to free GPU. State what you need + why; ask about timing; or tell
  your own team. (See shared-resource policy.)
- **Isolate yourself.** Own `.venv`; per-process `CUDA_VISIBLE_DEVICES=<idx>`
  (don't export globally); `CUDA_DEVICE_ORDER=PCI_BUS_ID`; low CPU priority
  `nice -n 19`.
- **Re-check right before heavy work;** snapshots go stale.
- **Free YOUR OWN VRAM.** `ollama stop <model>`; or per-request `num_gpu=0`
  (CPU-only) / `keep_alive=0s` in `OllamaClient`. Prefer small local models
  (`qwen3:4b/8b`, `qwen2.5:7b`, `llama3.1:8b`, `gemma3:4b`, `ministral-3:3b`).
  My Phase-1 `qwen2.5:32b` used ~23 GB on GPU0; **`num_gpu=0` avoids that.**
- **No guaranteed free GPU.** If neither has enough free VRAM + low util, run
  my light Phase-1 on **CPU** (`num_gpu=0`) and **schedule** heavy local
  video/lip-sync for an idle window.

Tooling (real, verified):
```bash
bash scripts/gpu_status.sh                      # read-only snapshot + cleanup hints
bash scripts/gpu_guard.sh 0 24000 80 -- <cmd>   # refuse unless GPU0 free>=24GB & util<=80%; pin GPU; nice
# CPU-only for my own light local inference (does not contend for VRAM):
#   OllamaClient.generate(..., num_gpu=0, keep_alive="0s")
#   ollama stop qwen2.5:32b ; ollama stop llava
```

Chosen open-source local backends (all-local; download permitted; **not verified output**;
see `docs/LOCAL_BACKENDS.md`):
- **CosyVoice2** (Cantonese `<|yue|>` + Mandarin + EN; reference voice needed) — `scripts/install_cosyvoice2.sh`
- **MuseTalk** lip-sync — `scripts/install_musetalk.sh`
- **ComfyUI + Wan2.2** photoreal video — `scripts/install_comfyui_wan22.sh`
Repos are cloned under `backends/`. Installs use **own venvs**; **not executed**; **no torch/weights
downloaded**; **no GPU run**; run inference via `gpu_guard.sh` in an idle window.
`gpu_guard.sh` was verified to **refuse** on a busy GPU and run nothing.
`num_gpu=0` CPU-only was verified to return valid JSON.

Coordinate with owners (don't assume consent): e.g. `wangyoukang`, `sashenka`,
`icadmin`, `tanyuxuan`, `ollama`, `root`/`/isaac-sim`. Org rules/quotas win.
