# More human appearance + age-matched voice/dialogue (future workflow)

Updated 2026-12-18. Applies to **future generated films** (`plan_builder.py`,
`script.py`, `voice_cast.py`, WanGP TTS/render/assemble helpers). Existing
`output/faith_*` plans, shots and films were not touched or re-rendered.

## Goal

Make generated characters feel like real people of a specific age and
appearance — both on screen and in their voice/dialogue:

1. **Lifelike human appearance in prompts**
   - `plan_builder.py` `BASE_STYLE` now asks for photorealistic real humans:
     natural skin texture, visible pores, fine lines, subtle asymmetry,
     realistic hair/eyes, authentic wardrobe, documentary lighting.
   - Strong negatives against `airbrushed skin`, `beauty filter`, `plastic`
     / `waxy` skin, `3D render`, `CGI`, `model-perfect symmetry`, `uncanny`.
   - Character appearance now appears near the start of every shot prompt
     (so it is never lost to truncation) and always includes age, gender,
     wardrobe, real-human skin/hair details, and a face-by-language hint when
     the look does not already state the ethnicity:
     - English version -> natural Western/European features (conflicting
       Chinese/Asian descriptors are cleaned from the look)
     - Mandarin / Cantonese -> natural Chinese/East Asian features
   - If a character description is incomplete, the planner synthesizes the
     missing age/gender/role description from the cast data.

2. **Voice matched to character age, gender and appearance**
   - `voice_cast.py` now correctly parses numeric ages (`58`, `"58"`, ints),
     English and Chinese age phrases (`58岁`, `六十多岁`, `二十出头`,
     `aged 58`, `late twenties`, `twenty-something`), and Chinese/English
     gender clues (e.g. `阿婆`, `小女孩`, `男孩`).
   - Age bands map to measured Kokoro speaker F0 plus natural speaking rate
     (child/teen/young adult/middle-aged/older), with a short human voice
     description (`voice_style`) and delivery hint (`voice_delivery`).
   - `script.py` re-casts each character deterministically from the
     character bible (name, role, age, gender, look) instead of trusting an
     LLM-generated voice list that could leave everyone on the default voice.
   - `plan_builder.py` runs `enrich_cast` so any missing voice fields are
     repaired from age/appearance; custom explicit `voice_sid` values that
     exist in the measured table are preserved.
   - Cantonese keeps its single VITS voice with conservative per-character
     `yue_pitch` (child/young/older/male/female).

3. **Dialogue that sounds like that person**
   - `prompts.py` / `script.py` now require each line to be written in the
     character's own age/role/appearance voice (vocabulary, rhythm, emotion)
     with natural spoken delivery (breath, pauses, warmth), not written prose,
     news-anchor narration, robotic phrasing, or interchangeable voices.
   - Missing `delivery` values are filled from the character's age/gender;
     `emotion` falls back to the scene emotion.
   - TTS (`wangp_pilot_tts.py`, `make_character_story_videos.py`) applies a
     small safe speed adjustment from emotion/delivery (±4%) on top of the
     age-based base speed, and records base speed, final speed, age, gender,
     voice target and voice style in the manifest.
   - `prompts.py` gives explicit age-shaped speech guidance (child, teenager,
     young adult, middle-aged adult, elder) so different ages do not sound the
     same, and `script.py` passes the same `dialogue_style_by_age` /
     `voice_match_rule` to the local script model.
   - Generic/missing per-line `delivery` values (e.g. just "natural" or
     "neutral") are replaced with an age- and gender-shaped delivery hint, and
     each line's `voice_profile` is filled from the speaker's age/gender profile.
   - `plan_builder.py` appends **age-appropriate** real-human face/skin details
     to each character's look: young characters get smooth natural skin/bright
     eyes, adults get subtle fine lines, middle-aged and older characters get
     natural creases/wrinkles and realistic greying or white hair. Each single
     character look also carries a relaxed natural expression.

## Lively, natural characters

- Camera beat directions include candid human performance cues (posture,
  gestures, breathing, blinking, micro-expressions, natural hair/cloth
  movement) and a short universal "never stiff or frozen" cue.
- Prompt assembly keeps **appearance + performance + action + style** in every
  prompt and adds scene visual/camera details only while they fit in the
  820-character budget. Two-character shots use a compact appearance block so
  both characters' age-appropriate real-human details survive alongside the
  action.
- Stronger negatives reject frozen/stiff/statue-like poses and lifeless eyes
  in addition to plastic/airbrushed/CGI looks.
- `prompts.py` / `script.py` instruct the script model to write active candid
  behavior in `action` and `visual_prompt` instead of stiff posed descriptions.

## Compatibility

- Old plans without `shot_frames`/`frames`/`stability` still work through the
  existing 121-frame and 0 s transition fallbacks.
- Explicit `voice_sid` values in hand-made casts are preserved when valid.
- Kokoro speaker id `0` is now handled correctly (previously `or 13` could
  silently replace sid 0 with 13).
- No existing film or voice file was re-rendered.

## Quick check

```bash
cd ~/autonomous-video-bot
.venv/bin/python -m py_compile \
  plan_builder.py script.py prompts.py languages.py voice_cast.py \
  scripts/wangp_pilot_tts.py scripts/wangp_pilot_render.py \
  scripts/wangp_pilot_assemble.py scripts/wangp_keyframe_render.py \
  scripts/generate_video_tasks.py scripts/make_character_story_videos.py \
  scripts/faith_qa.py
```
