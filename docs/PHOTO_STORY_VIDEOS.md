# Per-photo story videos (7 photos × 3 languages)

Status: **21/21 rendered + 3 combined films** (2026-12-08). Local only, no cloud,
no lip-sync, synthetic voices.

## Format

Vertical 704×1280, 24 fps, **15.5 s per photo**:

| Time | Segment | Content |
|---|---|---|
| 0.0–2.2 | Title card | blurred frame from the synthetic clip + title, subtitle, `n / 7` |
| 2.2–7.2 | Beat 1 | slow push-in, caption, narration line 1 |
| 7.2–12.2 | Beat 2 | slow pull-back, caption, narration line 2 |
| 12.2–15.5 | End card | closing line + series brand |

Visuals are the existing **un-watermarked `clip_raw.mp4`** renders (one clip per
photo, reused with different Ken Burns moves). No new GPU work; the source
photos were not face-animated. Music is an original 90 BPM ambient bed generated
locally with numpy. Captions use Noto Sans CJK (every glyph verified).

## Stories

| # | Photo | EN title | Beat 1 | Beat 2 |
|---|---|---|---|---|
| 1 | photo_01 | THE MORNING PAPER | city reads itself in black and white | a bus route, a cleaner park, a day begins |
| 2 | photo_02 | POSTED AT DAWN | reporter posts the first update before sunrise | by breakfast the city reads her screen |
| 3 | photo_03 | THE LOCAL HERO | everyone knows the woman in the blue vest | she listens first, then fixes what she can |
| 4 | photo_04 | THE LONG WALK HOME | one man, one bag, the same street | what he carries is heavier than it looks |
| 5 | photo_05 | THE PARK INCIDENT | one headline stops the city at breakfast | in the park the questions still wait |
| 6 | photo_06 | DINNER AT SIX | the whole world fits into one small room | a story, a meal, someone knitting |
| 7 | photo_07 | THE LAST DEADLINE | at midnight one editor is still at the desk | tomorrow's front page is decided now |

Mandarin and Cantonese versions are independent scripts (not literal
translations), written to sound natural in each language. Cantonese wording was
validated character-by-character against the sherpa-onnx lexicon (0 OOV).

## Voices

| Language | Engine | Pitch |
|---|---|---|
| EN | Piper `en_US-ryan-high` | 1.00 |
| 普通话 | Piper `zh_CN-huayan-medium` | 0.94 |
| 粤语 | sherpa-onnx VITS Cantonese | 0.94 |

One storyteller per language, loudness-normalised to −16 LUFS, fitted to each
beat. Synthetic voice — not a clone of anyone in the photos.

## Outputs

- `output/video_tasks/photo_01..07/story_{en,zh,yue}.mp4` — 21 shorts.
- `output/video_tasks/FILM_stories_{en,zh,yue}.mp4` — 7 stories concatenated,
  108.52 s each.
- `output/video_tasks/story_videos_summary.json` — paths, lines, durations, flags.
- Builder: `scripts/make_photo_story_videos.py`.

## Verified

- Every file: 15.50 s, 704×1280, 24 fps, H.264 + AAC mono, non-silent
  (mean ≈ −18 dB, peak ≈ −1 dB).
- Title / caption / end text present on every file (pixel check).
- 147 caption text files checked against the font cmap: **0 missing glyphs**.
- Scene luma: 82–89 for day scenes, 63.5 for the night-desk scene (photo_07,
  lifted from a dark 51.5 source).
- `watermark: false` — no AI corner mark (removed at the user's request).

## Honest limits

- **No lip-sync** (as agreed).
- Each short reuses **one 3.4 s clip** for both beats (different framing/motion),
  so the action repeats within a short.
- **EN uses the same Chinese-face visuals** as ZH/YUE.
- Cantonese not verified by a native speaker.
- Not pro-grade broadcast quality.
