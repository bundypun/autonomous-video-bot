# WanGP pilot — photo_01 ("街角新闻")

A ~94 s Mandarin short film built from **17 distinct generated shots** (not one
looped clip), with **6 synthetic speakers** (5 characters + narrator), each cast
to a different local voice by age/gender, plus captions, lower thirds and an
original music bed. Everything runs offline on this machine.

## Why this replaces the old long films

The earlier `long_zh.mp4` files were one 3.375 s Wan2.2 clip repeated with
15 Ken Burns moves. The picture never changed. Here every shot is a new
text-to-video generation with its own framing, location and action, cut every
5.04 s. The screen changes 17 times in 94 seconds.

## What is installed

| Piece | Location | Notes |
|---|---|---|
| WanGP 21.01 (+ mmgp 5.0) | `backends/WanGP` | cloned from `deepbeepmeep/Wan2GP`, HEAD 2026-12-09 |
| Python env | `backends/WanGP/env_venv` | Python 3.11.18, torch 2.10.0+cu130, diffusers 0.36.0 (venv created with `virtualenv`, because system python3.11 has no ensurepip) |
| Wan2.2 TI2V-5B weights | `backends/WanGP/ckpts` | `wan2.2_text2video_5B_mbf16.safetensors` (10.1 GB) |
| Wan2.2 VAE | `backends/WanGP/ckpts/Wan2.2_VAE.safetensors` | 2.8 GB |
| UMT5-XXL text encoder + tokenizer | `backends/WanGP/ckpts/umt5-xxl` | 11.4 GB + tokenizer |
| Kokoro-82M v1.1-zh (TTS, Apache-2.0) | `backends/sherpa-tts/kokoro-multi-lang-v1_1` | 103 voices, 24 kHz; used via `sherpa-onnx` 2.0.3 |
| AIShell-3 multi-speaker VITS (TTS, fallback) | `backends/sherpa-tts/vits-zh-aishell3` | 174 voices, 8 kHz; only a fallback |

GPU policy: nothing runs on a busy card. `scripts/pilot_run_when_free.sh`
waits for **3 consecutive idle samples** on GPU 1 (free ≥ 30 GB, util ≤ 45 %),
then hands over to `scripts/gpu_guard.sh` (which re-checks, pins
`CUDA_VISIBLE_DEVICES=1` and nices the process). GPU 0 is never touched.

## Cast and voice casting

Casting is measured, not guessed: every Kokoro speaker was synthesised on a
reference sentence and its median F0 computed (`casting/f0_table.json`).
Characters were then assigned by apparent age/gender, with a speaking rate.

| Character | Age / role | Speaker id | Measured F0 | Speed | Audition |
|---|---|---|---|---|---|
| 旁白 narrator | warm narrator | 13 | ~180 Hz | 0.95 | `voice/samples/narrator.wav` |
| 老周 Zhou | 58, editor | 68 | ~103 Hz | 0.88 | `voice/samples/zhou.wav` |
| 林岚 Lin | 29, reporter | 25 | ~200 Hz | 1.03 | `voice/samples/lin.wav` |
| 小雨 Xiaoyu | 9, letter writer | 41 | ~343 Hz | 1.00 | `voice/samples/xiaoyu.wav` |
| 阿凯 Akai | 23, delivery rider | 58 | ~125 Hz | 1.06 | `voice/samples/akai.wav` |
| 阿婆 Apo | 70, market vendor | 99 | ~162 Hz | 0.90 | `voice/samples/apo.wav` |

Listen to all six in order: `voice/samples/audition.mp3`.

19 lines, 81.3 s of speech. Each character speaks 2–3 times; the narrator
carries 6 lines.

## Pipeline

```
plan.json (17 shots, 19 lines, cast, cards)
        |
        +--> scripts/wangp_pilot_tts.py      Kokoro, per-character voice  -> voice/
        |
        +--> scripts/wangp_pilot_render.py   WanGP API, Wan2.2 TI2V-5B    -> shots/s01..s17.mp4
        |        121 frames, 1280x704, 24 fps, 30 steps, one clip per shot
        |
        +--> scripts/wangp_pilot_assemble.py  cards + cuts + captions +
                 lower thirds + music bed + loudnorm                     -> FILM_pilot_zh.mp4
```

WanGP is driven through its in-process API (`shared.api.init`,
`get_default_settings("ti2v_2_2")`, `submit_task`), so the model is loaded once
and reused for all 17 shots.

## Commands

```bash
cd /home/yuekun/autonomous-video-bot

# 1) voices (CPU only)
. .venv/bin/activate && python scripts/wangp_pilot_tts.py

# 2) render, only when GPU 1 is idle (waits, never disturbs others)
scripts/pilot_run_when_free.sh 1 30000 45

# or force a single shot for testing
scripts/gpu_guard.sh 1 28000 60 -- env WAN_GPU=1 \
  backends/WanGP/env_venv/bin/python scripts/wangp_pilot_render.py --only s01 --steps 30

# 3) assemble (CPU only)
. .venv/bin/activate && python scripts/wangp_pilot_assemble.py
```

The render is resumable: existing `shots/sXX.mp4` files are skipped.

### Remote control from another PC

`scripts/pilot_api_server.py` exposes this same pipeline over an authenticated
local HTTP API, and `scripts/pilot_api_client.py` is a dependency-free client.
Renders still go through `gpu_guard.sh` and are serialized. See
[`docs/PILOT_API.md`](PILOT_API.md) — start the server, then from the other PC:

```bash
python pilot_api_client.py plan --work my_film --plan plan.json
python pilot_api_client.py pipeline --work my_film --steps 30
python pilot_api_client.py download --path my_film/FILM_pilot_zh.mp4 --out FILM.mp4
```

`PILOT_WORK` now also overrides the TTS/assemble work folder, so the API can
target any `output/<work_dir>/` without editing scripts.

## Status (live)

| Step | State |
|---|---|
| WanGP + weights (10.1 + 2.8 + 11.4 GB) | downloaded, checksummed by size |
| torch 2.10 + cu130, `torch.cuda.is_available() = True` | OK (2 × RTX A6000) |
| Kokoro voices, 19 lines, 81.3 s speech | rendered (`voice/`), levels matched |
| Assembly (cards, cuts, captions, lower thirds, mix) | rehearsed end-to-end on a dummy-shot copy → `output/pilot_test/FILM_pilot_zh.mp4`, 94.21 s, -16.0 LUFS, true peak -1.5 dBFS |
| WanGP API settings (`ti2v_2_2`) verified in-process | `prompt`, `negative_prompt`, `resolution`, `video_length`, `num_inference_steps`, `guidance_scale`, `flow_shift`, `force_fps`, `seed` all exist |
| 17 shot renders | **waiting for an idle GPU 1 window** — `scripts/pilot_run_when_free.sh` is running, polls every 2 min, starts by itself |

`output/pilot_test/` is a rehearsal built from colour-bar clips so the timing,
captions and audio could be verified without touching a GPU. The real
`output/wangp_pilot_photo_01/shots/` is still empty.

## Honest limits

- **Character consistency.** Wan2.2 TI2V-5B is text-to-video. Recurring
  characters are described identically in every prompt and cast from six
  voices, but a 5B text-to-video model will not keep the exact same face from
  shot to shot. For frame-accurate identity you need a reference-to-video
  model (LTX-2.5 MSR, MiniMax H3 Ref2VA, SkyReels-V3 R2V), which are much
  larger downloads and are the documented next upgrade.
- **No lip-sync.** Not requested; the mouths are not driven by the audio.
- **Synthetic cast only.** The source photo is used for the *story* (newspaper
  page about recycling, buses, park clean-up), never as a face reference.
- **No on-screen generated text.** Every caption and card is drawn by ffmpeg
  with Noto Sans CJK; the model is told to avoid text because diffusion text
  is unreliable. Glyph audit: 147 unique characters, **0 missing**.
- **No watermark.** The old `AI-GENERATED` overlay is not used.
- **Music** is a numpy-generated ambient bed, not a licensed track.
