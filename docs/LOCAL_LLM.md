# Local LLM for the video workflow (no cloud, no credits)

The video engines were already local (Flux.2 Klein, Wan2.2 TI2V-5B, Kokoro).
This adds a **local text model** so the agent/planner can also run without paid
chat credits.

## Installed pieces

- Ollama binary: `~/.local/opt/ollama/bin/ollama` (v0.40.23, user-local, no sudo)
- Models: `~/.local/share/ollama/models`
- Server: `http://127.0.0.1:11435` (own port, never reconfigures a shared service)
- Start: `scripts/start_local_llm.sh`
- Stop: `scripts/stop_local_llm.sh`
- OpenCode provider: `~/.config/opencode/opencode.json`

The server is started with `CUDA_VISIBLE_DEVICES=""`, `OLLAMA_VULKAN=false`
and `OLLAMA_LLM_LIBRARY=cpu`, so it is **CPU-only**. `CUDA_VISIBLE_DEVICES=""`
alone is not enough on Ollama 0.40: its Vulkan runner still enumerates both
GPUs. Verify with `ollama ps`: PROCESSOR must say `100% CPU`.
It never touches GPU 0 (the renderer) or GPU 1 (owned by another user).

A user crontab `@reboot` line starts the server automatically after a reboot.

## Model

`qwen3:30b-a3b-instruct-2507-q4_K_M` — 30B mixture-of-experts with ~3B active
parameters, about 18.6 GB on disk. Strong Traditional Chinese, structured JSON,
and tool calling; runs at usable speed from RAM on the 32-core Threadripper.

## Start

```bash
cd /home/yuekun/autonomous-video-bot
scripts/start_local_llm.sh
curl -s http://127.0.0.1:11435/api/tags | python3 -m json.tool | head -n 20
```

Stop (frees RAM):

```bash
scripts/stop_local_llm.sh
```

## Smoke tests

```bash
# strict Traditional-Chinese JSON through the repo's own OllamaClient
OLLAMA_BASE_URL=http://127.0.0.1:11435 \
  .venv/bin/python scripts/local_llm_smoke.py

# OpenAI-compatible tool calling (the path OpenCode uses)
OLLAMA_BASE_URL=http://127.0.0.1:11435 \
  .venv/bin/python scripts/local_llm_tool_smoke.py
```

## OpenCode

`opencode models` lists `ollama/qwen3-30b-a3b` (alias configured with 64K
context and tool capability). To use it:

1. Keep `scripts/start_local_llm.sh` running.
2. In OpenCode, run `/models` and pick **Qwen3 30B A3B Instruct 2507 (local)**,
   or start a run with:

```bash
opencode run --model ollama/qwen3-30b-a3b "your prompt"
```

The current session keeps its existing model until you switch it. To make the
local model the default for new sessions, add to `~/.config/opencode/opencode.json`:

```json
"model": "ollama/qwen3-30b-a3b"
```

## Pipeline without any LLM

The seven-film batch is deterministic once the plan JSONs exist:

```bash
scripts/faith_run_all.sh                # faith_03..07: render -> assemble -> QA -> deliver
scripts/faith_render_all.sh faith_04_share faith_05_important
scripts/faith_assemble_all.sh faith_04_share faith_05_important
scripts/faith_deliver.sh
```

That path uses no chat model at all — only the local video/TTS engines.
