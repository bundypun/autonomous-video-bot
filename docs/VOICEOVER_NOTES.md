# Voiceover notes (local, offline, synthetic)

Status: **21/21 per-photo voiceover videos + 3 combined films produced** (2026-12-08).

## Engines (all offline, no cloud)

| Language | Engine | Notes |
|---|---|---|
| English | Piper `en_US-ryan-high` / `en_US-amy-medium` | male / female adult voices |
| Mandarin | Piper `zh_CN-huayan-medium` | single female voice; pitch-shifted per persona |
| Cantonese | sherpa-onnx VITS `vits-cantonese-hf-xiaomaiiwn` | female voice; pitch-shifted per persona |

Pitch shifting (`asetrate` + `atempo`) approximates apparent age/gender because
Piper ships one Mandarin voice and the Cantonese model is female. It is a
synthetic voice, **not** an impersonation or clone of any real person.

## Per-photo persona (from story age cues + rendered character)

| Photo | Persona | Pitch (zh/yue) | EN voice |
|---|---|---:|---|
| 01 | man, 45, reading paper | 0.86 | ryan |
| 02 | journalist, late 20s | 1.00 | amy |
| 03 | community worker, 36 | 0.98 | amy |
| 04 | man in street, 50 | 0.84 | ryan |
| 05 | reporter, 34 | 1.00 | amy |
| 06 | mother, 42 | 0.96 | amy |
| 07 | editor, 61 | 0.82 | ryan |

Each line is ~3 s, time-fitted (up to 1.45x tempo) to the 3.375 s clip, padded
and loudness-normalized to -16 LUFS.

## Outputs

- `output/video_tasks/photo_XX/video_{en,zh,yue}.mp4` (21 files)
- `output/video_tasks/FILM_all_photos_{en,zh,yue}.mp4` (3 combined films)
- `output/video_tasks/voiceover_summary.json` (texts, engines, pitch, tempo)

## Honest limits

- **No lip-sync** (MuseTalk weights not installed). Audio is narration over the clip.
- Videos are **synthetic characters**; the source photos were not face-animated.
- The **English film currently has the same Chinese-face visuals** as ZH/YUE.
  The face-by-language rule (Western face for EN) needs an EN-specific re-render.
- Lines are short because the clips are 3.4 s. Longer, pro-grade films need
  longer renders and a real pipeline.
- Cantonese output is a synthetic VITS voice with Cantonese pronunciation; it was
  not evaluated by a native speaker here.
