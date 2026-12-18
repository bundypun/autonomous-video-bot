# More shots + smoother/stable future video workflow

Updated 2026-12-18 for the **future generated-film workflow** (`plan_builder.py`
→ WanGP renderer → assembler/QA). Existing `output/faith_*` plans and films
were left untouched.

## New defaults

| Setting | Before | Now |
|---|---|---|
| Shots per film | 12–18 | **16–24** (≈3 beats per scene, capped at 24) |
| Frames per shot | 121 (5.04 s) | **81 (3.375 s, valid 4n+1 Wan2.2 length)** |
| Camera beats | 4 kinds | **8 kinds**: establish, action, detail, reaction, insert, over-shoulder, closeup, slow track |
| Transition | 0.25 s | **0.30 s gentle crossfade** |
| Deshake | broken ffmpeg args | **`deshake=rx=16:ry=16:edge=mirror`** in assembly |
| Timing | hardcoded 121 frames | reads per-shot `frames` / plan `shot_frames`; timeline accounts for xfade overlaps |

Shorter beats reduce model drift and keep each clip visually stable; more shots
(and rotating the 8 camera beats across scenes) make the edit feel smoother and
more varied without fast/whip camera moves.

## Changed files

- `plan_builder.py` — new defaults, 8 beat templates, per-scene beat rotation,
  16–24 shot distribution, per-shot `frames`/`duration_s`, stronger negative
  prompt (flicker/warping/morphing/sudden motion), 0.3 s stability settings.
- `prompts.py`, `script.py` — LLM instructions/defaults updated for 16–24 shots
  at ~3.4 s each and shorter dialogue lines.
- `scripts/generate_video_tasks.py` — package metadata reflects the new shot plan.
- `scripts/wangp_pilot_render.py` — uses plan/per-shot frame count (defaults to
  121 for old plans; `--frames 0` = use plan).
- `scripts/wangp_pilot_assemble.py` — dynamic shot durations, accurate xfade
  timeline for audio/captions, valid deshake filter, safe empty-caption path.
- `scripts/faith_qa.py` — dynamic duration/timeline/contact sheet, language-aware film path.
- `scripts/faith_render_all.sh`, `faith_assemble_all.sh`, `faith_keyframes.sh` —
  expected counts read from `plan.json` / `keyframes.json` instead of hardcoded 8.

## Notes

- `SHOT_FRAMES = 81` is a verified Wan2.2 length; if you change it, keep the
  4n+1 constraint (e.g. 85, 89, 97).
- Old plans missing `shot_frames`/`frames` keep working with 121-frame fallback.
- No GPU render or existing film re-render was performed for this change; a CPU
  smoke test validated plan generation, xfade timeline math, assembly and QA.
