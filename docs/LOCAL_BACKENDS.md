# Chosen local backends (honest status)

You selected, with **open-source downloads permitted** and **all-local** (no cloud):

1. **Voiceover incl. Cantonese → CosyVoice2**
2. **Lip-sync → MuseTalk**
3. **Photoreal video → ComfyUI + Wan2.2**
4. **Shared-GPU coordination** (see `scripts/gpu_guard.sh`, `scripts/gpu_status.sh`)

## Verified vs. NOT verified (be precise)

**Verified in this session:**
- All three repos **cloned** locally under `backends/` (`CosyVoice`, `MuseTalk`, `ComfyUI`).
- **Cantonese support in CosyVoice source:** `example.py` → `<|zh|><|en|><|ja|><|yue|><|ko|> … Cantonese`; `tokenizer.py` `"yue" -> "cantonese"`. `CosyVoice2-0.5B` exists (`FunAudioLLM/CosyVoice2-0.5B`). Current main **also** ships **Fun-CosyVoice 3.0** with **18+ Chinese dialects incl. Guangdong**.
- Install scripts `bash -n` clean; `scripts/gpu_*.sh` verified.
- Phase-1 (local Ollama story + trilingual screenplay) verified separately.
- Download infra: `pip`, `git`, `huggingface_hub` + `hf`, network, ~202 GB free.

**NOT verified / NOT done (don't assume):**
- **No torch installed; no CUDA verified; no model weights downloaded; no GPU run; no audio/video produced.**
- **No claim of pro-grade, real-human, lip-synced, Cantonese-verified output.** Source-level Cantonese support ≠ verified "great voiceover".
- **CosyVoice2 needs a reference voice clip** (`prompt_speech_16k`) for zero-shot voice; none provided; synthetic-voice consent required.
- **MuseTalk** needs its full weight set (script downloads several); not run.
- **ComfyUI + Wan2.2** needs matching model files + a verified Wan2.2 workflow; native Wan support depends on ComfyUI version; not run.
- **Shared ~100%-util GPU:** can't verify output until an idle/scheduled GPU window; can't disrupt other users.

## Install (isolated; safe; review first; NOT executed here)

```bash
# 1) CosyVoice2  (+Cantonese <|yue|>; NOT verified output)
bash scripts/install_cosyvoice2.sh        # own venv; torch; hf download CosyVoice2-0.5B

# 2) MuseTalk    (NOT verified output)
bash scripts/install_musetalk.sh          # own venv; torch; review download_weights.sh

# 3) ComfyUI + Wan2.2  (NOT verified output)
WAN_MODEL=Wan-AI/Wan2.2-TI2V-5B bash scripts/install_comfyui_wan22.sh   # own venv; torch; hf download
```

PyTorch CUDA wheel must match this machine (driver CUDA 13.0; **shared** GPU). Verify
`python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` — but
`cuda.is_available()` ≠ enough free VRAM on this shared PC. Installing packages/downloading
weights doesn't contend for GPU; **running inference does** → use `gpu_guard.sh` + idle window.

## Wan2.2 model variants (pick one; ~GBs)

- `Wan-AI/Wan2.2-TI2V-5B` (TI2V-5B, smaller; text/image→video)
- `Wan-AI/Wan2.2-T2V-A14B` (T2V MoE 14B)
- `Wan-AI/Wan2.2-I2V-A14B` (I2V MoE 14B)
- `Wan-AI/Wan2.2-S2V-14B` (speech-to-video) — optional, unverified
- `...-Diffusers` variants exist; ComfyUI native vs `ComfyUI-WanVideoWrapper` — verify for your ComfyUI version.

## CosyVoice2 usage sketch (UNVERIFIED; needs reference voice)

```python
from cosyvoice.cli.cosyvoice import CosyVoice2
cv = CosyVoice2('pretrained_models/CosyVoice2-0.5B', load_jit=False, load_trt=False, load_vllm=False, fp16=False)
# tag: Mandarin <|zh|> | English <|en|> | Cantonese <|yue|> | Japanese <|ja|> | Korean <|ko|>
for j in cv.inference_cross_lingual('<|yue|>' + text, prompt_speech_16k, stream=False):
    ...  # torchaudio.save(out, j['tts_speech'], cv.sample_rate)
```
Needs `prompt_speech_16k` (a reference voice you have rights to). Cantonese reference recommended. NOT tested here.

## Wiring

Implement `adapters.tts.TTSBackend`, `adapters.lipsync.LipSyncBackend`, `adapters.video.VideoBackend`
and pass them to `pipeline.run_full(...)`. Defaults remain `Blocked*` (honest; never faked; no cloud).
`assemble.concat_and_mux` assembles real outputs once clips + audio exist.
**MuseTalk** CLI: `backends/MuseTalk/scripts/inference.py` / `inference.sh` (+ `scripts.preprocess`).
**ComfyUI** HTTP: `POST 127.0.0.1:8188/prompt`, `GET /history`, `GET /view`. Verify workflow JSON.
**All local; no cloud Grok; no cloud LLM.** Synthetic characters; no real-person cloning w/o consent.

## Shared-GPU

Run inference through `scripts/gpu_guard.sh <gpu> <min_free_mib> <max_util> -- <cmd>`.
Don't kill/restart shared jobs or shared `ollama serve`. Stop only YOUR models (`ollama stop …`).
Prefer `num_gpu=0` CPU for my light Phase-1. Schedule heavy jobs; coordinate with owners.
