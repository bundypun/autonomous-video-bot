# Lively, natural characters (not stiff) — future workflow

Updated 2026-12-18. Applies to future plans only (`plan_builder.py`, `prompts.py`,
`script.py`, `generate_video_tasks.py`); existing rendered films were not changed.

## What changed

Character performance is now written into every shot prompt, while the camera
stays slow/stable so the film remains smooth:

- `plan_builder.py` camera beats now carry a **performance** direction per beat
  (e.g. action: relaxed posture + active hand gestures + breathing shoulders +
  head turns; closeup: natural blinks + micro-expressions + slight head
  movement; track: natural walking rhythm and arm swing; two-shot: eyes
  glancing between characters and changing expressions).
- Every character shot also gets a universal performance cue:
  *candid unposed human performance, continuous natural movement, breathing,
  blinking, micro-expressions, relaxed hands and posture, subtle weight shifts,
  lively but not exaggerated, not stiff, not frozen.*
- Non-character beats (establishing/insert) get living ambient motion instead
  of looking like a frozen still.
- `NEGATIVE` now rejects `frozen mannequin, stiff pose, stiff limbs,
  statue-like, motionless, lifeless expression, dead eyes, blank stare,
  T-pose, robotic posture, awkward rigid body`.
- `BASE_STYLE` and the compact human style call for candor and natural
  expression; `HUMAN_STYLE_SHORT` includes lively eyes and micro-expressions.
- Shot prompts use a budget-safe builder (`PROMPT_LIMIT = 820`): character
  appearance, performance, action and the human style cue always stay in the
  prompt; scene visual/camera details are added only while they fit. Two-shot
  beats use a compact appearance block so both characters keep their
  age-appropriate details.
- `prompts.py` / `script.py` instruct the local LLM to write `action` and
  `visual_prompt` as active candid behavior (turning, gesturing, glancing,
  smiling faintly, breathing, shifting weight, walking, handling an object)
  rather than posed or still descriptions.
- `generate_video_tasks.py` video prompt notes and film-package metadata
  include `lively_natural_performance: true`.

## Still compatible

- Existing `faith_*` plans/films untouched; old plans without performance
  fields still render as before.
- Camera stability work from the previous update (81-frame shots, gentle
  0.3 s crossfade, valid deshake) is unchanged.
