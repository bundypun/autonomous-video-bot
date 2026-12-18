# Local render notes — Wan2.2 TI2V-5B (verified 2026-12-08)

This is the verified, real local video path used for `Desktop/Video tasks`.
No cloud, no fake output, shared-GPU safe.

## What was verified

- GPU: `NVIDIA RTX A6000` GPU 0, idle at render time via `scripts/gpu_guard.sh`.
- Runtime: `backends/.torch-smoke` (Python 3.10, torch `2.14.1+cu130`,
  `cuda.is_available()==True`, diffusers `0.39.0`, transformers `4.51.3`, numpy `1.26.4`).
- Weights: `backends/ComfyUI/models/Wan2.2-TI2V-5B` (diffusers-format TI2V-5B,
  `Wan2.2_VAE.pth`, `models_t5_umt5-xxl-enc-bf16.pth`, `google/umt5-xxl` tokenizer).
- Output: `704x1280`, H.264, 24 fps, 81 frames (3.375 s), 35 sampling steps.
- Measured time: ~6 min 25 s per clip on one A6000 (with CPU offload).
- `49` frames with 30 steps also worked (~2 min 50 s).

## Required local patches (third-party clone, not project code)

`backends/Wan2.2` has no `flash_attn` installed, so two small patches were applied:

1. `wan/modules/model.py`
   - `from .attention import attention, flash_attention`
   - both attention call sites use `attention(...)` instead of `flash_attention(...)`.
2. `wan/modules/attention.py`
   - the existing SDPA fallback now builds a boolean padding mask from `k_lens`,
     so cross-attention does not attend to padded text tokens.

These only affect the cloned Wan2.2 repo. They are not needed if `flash_attn`
is installed later.

## Memory note

- `--offload_model False` at 81 frames OOMs during VAE decode (~46 GB used).
- Use `--offload_model True` and
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- The VAE in this version does not tile decode.

## Exact command

```bash
cd /home/yuekun/autonomous-video-bot
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
bash scripts/gpu_guard.sh 0 20000 35 -- \
  backends/.torch-smoke/bin/python backends/Wan2.2/generate.py \
  --task ti2v-5B --size "704*1280" --frame_num 81 --sample_steps 35 \
  --base_seed 42 --offload_model True \
  --ckpt_dir /home/yuekun/autonomous-video-bot/backends/ComfyUI/models/Wan2.2-TI2V-5B \
  --prompt "<cinematic prompt>" \
  --save_file /home/yuekun/autonomous-video-bot/output/video_tasks/photo_01/clip_raw.mp4
```

Batch driver: `scripts/render_video_tasks.py` (per-photo prompts, watermark,
concat, `render_summary.json`).

## Honest limits of this render

- Text-to-video with **synthetic characters**; source photos are **not** used as
  frames and real faces are **not** animated (consent / deepfake avoidance).
- **No voiceover**, **no lip-sync**, **no Mandarin/English/Cantonese audio
  versions**. Those still need CosyVoice2 weights + consented reference voices,
  and MuseTalk weights, plus an idle-GPU window.
- 5B model, 35 steps, 3.4 s per clip → **not pro-grade**.
- Every output is watermarked `AI-GENERATED` and marked in its manifest.
