"""Turn a Phase-1 story/script into a shot-rich WanGP pilot plan.

The generated plan is compatible with scripts/wangp_pilot_tts.py,
scripts/wangp_pilot_render.py and scripts/wangp_pilot_assemble.py.

Design goals from the user:
  * realistic live-action humans and real-world scenes, never robot/CGI;
  * every character has their own scripted dialogue and age-matched voice;
  * more shots per film, planned as camera beats, so the story moves smoothly;
  * slow/stable camera language and gentle transitions to avoid shaky motion.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from languages import face_look_hint
from voice_cast import (
    build_voice_cast,
    default_delivery,
    enrich_cast,
    find_cast_member,
    infer_gender,
    parse_age,
    yue_pitch,
)

RESOLUTION = os.environ.get("ATTRACTIVE_RESOLUTION", "1280x704")
FPS = 24
# 81 frames = 3.375s at 24fps (valid Wan2.2 length: 4n+1). Shorter beats keep
# the image model from drifting and let gentle crossfades carry the motion.
SHOT_FRAMES = 81
MIN_SHOTS = 16
MAX_SHOTS = 24

# Camera beats are deliberately slow and stable, while the *people* inside
# each shot stay alive: relaxed posture, breathing, blinking, small gestures,
# changing expressions and natural hair/cloth motion. More beats give each film
# 16-24 distinct shots, so scenes flow smoothly without long, unstable clips or
# stiff, frozen character poses.
BEATS: Sequence[Dict[str, str]] = (
    {
        "kind": "establish",
        "size": "wide establishing shot",
        "motion": "locked-off camera with a very slow, subtle push-in",
        "performance": (
            "natural ambient movement, people walking and gesturing organically, "
            "swaying hair and clothes, living atmosphere"
        ),
    },
    {
        "kind": "action",
        "size": "medium shot",
        "motion": "slow stabilized dolly-in, steady framing",
        "performance": (
            "relaxed natural posture, active hand gestures, breathing shoulders, "
            "natural head turns, lively changing expressions, moving hair and clothes"
        ),
    },
    {
        "kind": "detail",
        "size": "close-up detail shot",
        "motion": "gentle macro drift, locked exposure",
        "performance": (
            "natural hand and finger movement, relaxed grip, subtle breathing "
            "and fabric motion, small realistic shifts of attention"
        ),
    },
    {
        "kind": "reaction",
        "size": "medium two-shot / reaction",
        "motion": "slow lateral glide, steady horizon",
        "performance": (
            "genuine changing expressions, blinking eyes glancing between each other, "
            "natural head turns, soft hand gestures, warm unposed body language"
        ),
    },
    {
        "kind": "insert",
        "size": "tight insert shot",
        "motion": "locked-off camera with a slow, subtle tilt",
        "performance": (
            "subtle living motion in hands, fabric and ambient details, "
            "gentle natural light shifts, never a frozen still"
        ),
    },
    {
        "kind": "over_shoulder",
        "size": "over-the-shoulder medium shot",
        "motion": "slow stabilized push-in, steady framing",
        "performance": (
            "natural leaning posture, listening and replying with small head nods, "
            "breathing shoulders, expressive hands, lively face"
        ),
    },
    {
        "kind": "closeup",
        "size": "close-up portrait shot",
        "motion": "locked-off camera with a very slow gentle push-in",
        "performance": (
            "bright living eyes with natural blinks, subtle smile and micro-expressions, "
            "relaxed breathing, tiny natural head movements, hair moving slightly"
        ),
    },
    {
        "kind": "track",
        "size": "medium-wide follow shot",
        "motion": "slow stabilized lateral track, steady horizon",
        "performance": (
            "natural walking rhythm, relaxed arm swing, easy unposed gait, "
            "slight body bounce, hair and clothes moving with each step"
        ),
    },
)
PERFORMANCE_STYLE = (
    "candid unposed human performance, continuous natural movement, breathing, blinking, "
    "micro-expressions, relaxed hands and posture, subtle weight shifts, lively but not "
    "exaggerated, not stiff, not frozen"
)
PERFORMANCE_STYLE_SHORT = (
    "candid unposed movement, natural breathing, blinking, gestures, "
    "lively micro-expressions, never stiff or frozen"
)
NEGATIVE = (
    "text, letters, watermark, logo, caption, subtitles, robot, android, doll, mannequin, "
    "frozen mannequin, stiff pose, stiff limbs, statue-like, motionless, lifeless expression, "
    "dead eyes, blank stare, T-pose, robotic posture, awkward rigid body, "
    "CGI, 3D render, cartoon, anime, illustration, painting, video game, airbrushed skin, "
    "beauty filter, porcelain skin, plastic skin, waxy face, rubber skin, synthetic smooth face, "
    "uncanny, model-perfect symmetry, unnatural skin, oversaturated colour, shaky camera, jitter, "
    "flicker, warping, morphing, whip pan, unstable handheld, sudden movement, "
    "fast camera movement, blurry, deformed hands, extra fingers, duplicate faces, distorted faces"
)
BASE_STYLE = (
    "REALISTIC photorealistic live-action film, lifelike real human faces and bodies with natural "
    "skin texture, visible pores, fine lines and subtle asymmetry, realistic hair and eyes, "
    "authentic wardrobe and natural imperfections, candid unposed body language, lively expressive "
    "eyes and faces, continuous natural breathing and micro-movement, real-world location, "
    "available natural light, shallow depth of field, 35mm documentary cinematography with subtle "
    "grain, steady locked-off or slow stabilized camera, smooth continuous motion, cool muted "
    "blue-violet grade with warm practical lights, no generated on-screen text"
)
HUMAN_STYLE_SHORT = (
    "photorealistic live-action film, real humans with natural skin, pores, fine lines, "
    "realistic hair, candid unposed body language, lively eyes"
)
PROMPT_LIMIT = 820
_ETHNIC_HINT_RE = re.compile(
    r"\b(?:chinese|asian|east asian|western|european|caucasian|white|black|african|latino|"
    r"latina|hispanic|indian|middle eastern|arab|korean|japanese)\b|"
    r"中国|中國|華人|华人|亞洲|亚洲|西方|歐洲|欧洲",
    re.I,
)
_GENDER_HINT_RE = re.compile(
    r"\b(?:man|woman|male|female|boy|girl|gentleman|lady|person)\b|"
    r"男|女|父亲|母親|母亲|爸爸|妈妈|太太|先生|阿婆|阿公|奶奶|爷爷",
    re.I,
)
_AGE_HINT_RE = re.compile(
    r"\b(?:year[- ]old|years[- ]old|child|kid|teen|teenager|young|middle[- ]aged|"
    r"elderly|old|baby|toddler|aged?|[0-9]{1,3}s)\b|\d{1,3}\s*(?:岁|歲)",
    re.I,
)


def _slug(text: Any, fallback: str = "shot") -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff]+", "_", str(text or ""), flags=re.UNICODE).strip("_")
    return (s[:28] or fallback)


def _truncate(text: Any, limit: int = 90) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= limit:
        return s
    cut = s[: limit - 1].rstrip()
    # For Latin text, cut on a word boundary instead of leaving half a word.
    if re.search(r"[A-Za-z]", s[:limit]) and " " in cut:
        last_space = cut.rfind(" ")
        if last_space >= int(limit * 0.55):
            cut = cut[:last_space]
    cut = cut.rstrip(" ,;:-")
    return cut + "…"


def _sanitize_look_ethnicity(look: str, lang: str) -> str:
    """Keep appearance descriptions consistent with the face-by-language rule."""
    key = str(lang or "").strip().lower()
    if key in {"en", "english"}:
        look = re.sub(
            r"\b(?:chinese|east asian|asian|korean|japanese)\b|"
            r"中国|中國|華人|华人|中国人|中國人|亚洲|亞洲",
            "", look, flags=re.I,
        )
    elif key in {"zh", "mandarin", "yue", "cantonese"}:
        look = re.sub(
            r"\b(?:western|european|caucasian|american|british)\b|西方|歐美|欧美|白人",
            "", look, flags=re.I,
        )
    return re.sub(r"\s{2,}", " ", look).strip(" ,;")


def _age_human_details(age: Optional[int], gender: str = "unknown") -> str:
    """Age-appropriate real-human facial/skin detail for visual prompts."""
    if age is None:
        return "natural skin, pores, realistic hair, expressive eyes"
    if age < 20:
        return "real young human, smooth natural skin, pores, bright eyes, real hair"
    if age < 35:
        return "real young adult, natural skin, pores, subtle fine lines, real hair"
    if age < 50:
        return "real adult, mature natural skin, pores, faint eye lines, real hair"
    if age < 65:
        return "real middle-aged adult, natural skin, pores, fine lines, greying hair"
    return "real older adult, age-appropriate wrinkles, pores, grey or white hair, gentle eyes"


def _look_text_for(
    entry: Dict[str, Any], lang: str = "", *, compact: bool = False
) -> str:
    """Build a lifelike, self-contained human appearance phrase for prompts."""
    look = str(
        entry.get("look") or entry.get("appearance") or entry.get("wardrobe") or ""
    ).strip()
    look = re.sub(r"\bsynthetic (?:character|human)s?\b", "fictional real human", look, flags=re.I)
    look = _sanitize_look_ethnicity(look, lang)
    look = _truncate(look, 78 if compact else 120)
    age = parse_age(
        entry.get("age_years"), entry.get("age_range"), entry.get("role"),
        look, entry.get("notes"),
    )
    gender = infer_gender({**entry, "look": look})
    descriptors: List[str] = []
    if look:
        descriptors.append(look.rstrip(" .;…"))
    if age is not None and not (
        re.search(rf"\b{age}\b", look) or _AGE_HINT_RE.search(look)
    ):
        descriptors.append(f"appears about {age}")
    if gender in {"female", "male"} and not _GENDER_HINT_RE.search(look):
        descriptors.append("woman" if gender == "female" else "man")
    wardrobe = str(entry.get("wardrobe") or "").strip()
    if wardrobe and wardrobe.lower() not in look.lower():
        descriptors.append(_truncate(wardrobe, 45 if compact else 60))
    hint = face_look_hint(lang)
    if hint and not _ETHNIC_HINT_RE.search(" ".join(descriptors)):
        descriptors.append(hint)
    descriptors.append(_age_human_details(age, gender))
    if not compact:
        descriptors.append("natural relaxed expression")
    return ", ".join(p for p in descriptors if p)


def _character_looks(
    script: Dict[str, Any],
    voice_cast: List[Dict[str, Any]],
    lang: str = "",
    *,
    compact: bool = False,
) -> Dict[str, str]:
    entries: List[Dict[str, Any]] = []
    by_name: Dict[str, Dict[str, Any]] = {}
    for c in script.get("character_bible", []) or []:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name") or "").strip()
        if name:
            entries.append(c)
            by_name[name.lower()] = c
    cast_by_name: Dict[str, Dict[str, Any]] = {}
    for c in voice_cast or []:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name") or "").strip()
        if not name or c.get("id") == "narrator":
            continue
        cast_by_name[name.lower()] = c
        if name.lower() not in by_name:
            entries.append(c)
            by_name[name.lower()] = c
    looks: Dict[str, str] = {}
    for entry in entries:
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        merged = dict(entry)
        other = cast_by_name.get(name.lower()) or {}
        for key in (
            "look", "appearance", "role", "age_years", "age_range",
            "apparent_gender", "wardrobe", "notes",
        ):
            if not merged.get(key) and other.get(key):
                merged[key] = other[key]
        looks[name] = _look_text_for(merged, lang, compact=compact)
    return looks


def _compose_shot_prompt(
    header: str,
    look_text: str,
    performance: str,
    action: str,
    visual: str,
    camera: str,
    motion: str,
    *,
    limit: int = PROMPT_LIMIT,
) -> str:
    """Build a prompt that keeps appearance/performance/action and style cue.

    Optional scene details are added only while they fit, so truncation never
    cuts off the character's age/appearance or the living-performance cues.
    """
    tail = HUMAN_STYLE_SHORT
    essential = [p for p in (header, look_text, performance, action) if p]
    base = ", ".join(essential + [tail])
    if len(base) > limit:
        # Last-resort safety: shorten action/performance prose but always keep
        # the appearance block and the style tail.
        room = max(80, limit - len(tail) - len(header) - len(look_text) - 10)
        perf = _truncate(performance, max(70, int(room * 0.62)))
        act = _truncate(action, max(40, room - len(perf) - 2))
        base = ", ".join(p for p in (header, look_text, perf, act, tail) if p)
        return _truncate(base, limit)
    parts = list(essential)
    for optional in (visual, camera, motion):
        if not optional:
            continue
        candidate = ", ".join(parts + [optional, tail])
        if len(candidate) <= limit:
            parts.append(optional)
    return ", ".join(parts + [tail])


_LANG_VERSION_ALIASES = {
    "zh": "mandarin",
    "zh-cn": "mandarin",
    "zh-hans": "mandarin",
    "mandarin": "mandarin",
    "en": "english",
    "en-us": "english",
    "en-gb": "english",
    "english": "english",
    "yue": "cantonese",
    "zh-hk": "cantonese",
    "zh-hant": "cantonese",
    "cantonese": "cantonese",
}


def _normalize_dialogue(script: Dict[str, Any], lang: str) -> List[Dict[str, Any]]:
    versions = script.get("versions", {}) or {}
    key = str(lang or "").strip().lower()
    key = _LANG_VERSION_ALIASES.get(key, key)
    v = {}
    if isinstance(versions, dict):
        # script.py stores localized versions under mandarin/english/cantonese,
        # while plans use short keys zh/en/yue. Accept both conventions.
        v = versions.get(key) or versions.get(lang) or {}
    rows = []
    for d in v.get("dialogue", []) or []:
        if isinstance(d, dict) and str(d.get("text") or "").strip():
            rows.append(dict(d))
    if not rows:
        for d in v.get("voiceover", []) or []:
            if isinstance(d, dict) and str(d.get("text") or "").strip():
                row = dict(d)
                row.setdefault("speaker", "narrator")
                rows.append(row)
    if not rows:
        for d in v.get("subtitles", []) or []:
            if isinstance(d, dict) and str(d.get("text") or "").strip():
                row = dict(d)
                row.setdefault("speaker", "narrator")
                rows.append(row)
    return rows


def _choose_shot_count(scenes: Sequence[Dict[str, Any]], max_shots: int = MAX_SHOTS) -> int:
    """Aim for ~3 camera beats per scene, clamped to 16-24 shots."""
    cap = max(1, int(max_shots))
    if not scenes:
        return min(cap, MIN_SHOTS)
    wanted = max(MIN_SHOTS, len(scenes) * 3)
    return min(cap, wanted)


def _beat_for_scene(scene: Dict[str, Any], beat_index: int, *, use_characters: bool) -> Dict[str, Any]:
    beat = BEATS[beat_index % len(BEATS)]
    chars = [str(x) for x in (scene.get("characters") or []) if x]
    if not use_characters:
        chars = []
    if beat["kind"] in ("establish", "insert"):
        chars = []
    elif beat["kind"] in ("action", "detail", "over_shoulder", "closeup"):
        chars = chars[:1]
    else:
        chars = chars[:2]
    return {**beat, "characters": chars}


def build_plan(
    script: Dict[str, Any],
    *,
    story: Optional[Dict[str, Any]] = None,
    lang: str = "zh",
    style: Optional[Dict[str, Any]] = None,
    voice_cast: Optional[List[Dict[str, Any]]] = None,
    max_shots: int = MAX_SHOTS,
) -> Dict[str, Any]:
    """Build a shot-rich, voice-cast plan for one language."""
    style = style or {}
    if voice_cast:
        # Repair/fill voice fields from each character's age/appearance/gender
        # so an LLM or custom cast cannot leave characters sharing a default voice.
        voice_cast = enrich_cast(voice_cast)
    else:
        voice_cast = build_voice_cast(story or script)
    scenes = [s for s in script.get("scenes", []) if isinstance(s, dict)]
    if not scenes:
        raise ValueError("script has no scenes; cannot build a film plan")

    cast: List[Dict[str, Any]] = []
    for c in voice_cast:
        item = dict(c)
        if lang == "yue":
            item["voice_backend"] = "sherpa-yue"
            item["yue_pitch"] = round(
                yue_pitch(str(item.get("voice_target") or ""), float(item.get("measured_f0") or 180)), 3
            )
            item["voice_sid"] = None  # yue VITS is a single speaker, pitched per character
        cast.append(item)

    looks = _character_looks(script, cast, lang)
    looks_lower = {k.lower(): v for k, v in looks.items()}
    looks_compact = _character_looks(script, cast, lang, compact=True)
    looks_compact_lower = {k.lower(): v for k, v in looks_compact.items()}
    dialogue = _normalize_dialogue(script, lang)
    by_scene: Dict[int, List[Dict[str, Any]]] = {}
    for d in dialogue:
        try:
            idx = int(d.get("scene") or 0)
        except Exception:
            idx = 0
        by_scene.setdefault(idx, []).append(d)

    shot_total = _choose_shot_count(scenes, max_shots)
    per_scene = shot_total // len(scenes)
    extra = shot_total % len(scenes)
    line_gap = max(1.0, (SHOT_FRAMES / FPS) * 0.48)
    shots: List[Dict[str, Any]] = []
    sid = 0
    for s_idx, scene in enumerate(scenes, 1):
        sc_no = int(scene.get("index") or s_idx)
        lines = by_scene.get(sc_no, []) or by_scene.get(s_idx, [])
        count = per_scene + (1 if s_idx <= extra else 0)
        # Rotate the beat order per scene so the whole film uses all 8 camera beats.
        offset = (s_idx - 1) % len(BEATS)
        beats = [(offset + b) % len(BEATS) for b in range(max(1, count))]
        for b_i in beats:
            sid += 1
            beat = _beat_for_scene(scene, b_i, use_characters=True)
            shot_chars = beat["characters"]
            if len(shot_chars) > 1:
                source_looks, source_lower = looks_compact, looks_compact_lower
            else:
                source_looks, source_lower = looks, looks_lower
            look_texts = [
                source_looks.get(n) or source_lower.get(str(n).strip().lower()) or ""
                for n in shot_chars
            ]
            look_text = "; ".join(t for t in look_texts if t)
            location = str(scene.get("location") or "").strip()
            visual = str(scene.get("visual_prompt") or "").strip()
            action = str(scene.get("action") or "").strip()
            camera = str(scene.get("camera") or "").strip()
            # Character appearance and living performance come early so
            # truncation never drops the details that make people look real.
            if shot_chars:
                performance = f"{beat['performance']}, {PERFORMANCE_STYLE_SHORT}"
            else:
                performance = (
                    f"{beat['performance']}, living natural atmosphere with subtle continuous "
                    "motion, not a frozen still"
                )
            header = f"{beat['size']} at {location}" if location else beat["size"]
            prompt = _compose_shot_prompt(
                header,
                look_text,
                performance,
                action,
                visual,
                camera,
                beat["motion"],
            )

            title_bits = [str(scene.get("slug") or scene.get("title") or f"Scene {sc_no}"), beat["kind"]]
            shot_lines = []
            scene_emotion = str(scene.get("emotion") or "").strip()
            if lines:
                # Prefer a speaker who is visible in this shot.
                ordered = sorted(lines, key=lambda d: 0 if str(d.get("speaker")) in shot_chars else 1)
                take = ordered[: 2 if beat["kind"] == "reaction" else 1]
                if take:
                    for n, d in enumerate(take):
                        member = find_cast_member(cast, d.get("speaker"))
                        delivery = str(d.get("delivery") or "").strip() or default_delivery(
                            member.get("age_years"),
                            str(member.get("apparent_gender") or "unknown"),
                        )
                        shot_lines.append({
                            "who": str(member.get("id") or "narrator"),
                            "speaker": str(d.get("speaker") or member.get("name") or "Narrator"),
                            "text": str(d.get("text") or "").strip(),
                            "emotion": str(d.get("emotion") or scene_emotion or "natural").strip(),
                            "delivery": delivery,
                            "voice_style": str(member.get("voice_style") or ""),
                            "at": round(0.30 + n * line_gap, 2),
                        })
                    # Remove used lines so the film does not repeat the same words.
                    for d in take:
                        if d in lines:
                            lines.remove(d)

            shots.append({
                "id": f"s{sid:02d}",
                "title": _slug(" ".join(title_bits), f"shot_{sid:02d}"),
                "scene": sc_no,
                "beat": beat["kind"],
                "frames": SHOT_FRAMES,
                "duration_s": round(SHOT_FRAMES / FPS, 3),
                "cast": [str(find_cast_member(cast, n).get("id") or "narrator") for n in shot_chars],
                "prompt": prompt,
                "motion": "",  # renderer uses prompt; motion field reserved for overrides
                "beat_performance": beat["performance"],
                "lines": shot_lines,
                "seed": 170000 + sid * 37,
            })
            if len(shots) >= shot_total:
                break
        if len(shots) >= shot_total:
            break

    title = str(script.get("title") or "").strip()
    if not title and story:
        title = str(story.get("title_suggestion") or "").strip()
    title = title or "A City, A Story"
    logline = str(script.get("logline") or "").strip()
    if not logline and story:
        logline = str(story.get("summary") or "").strip()
    logline = logline or "Real people. Real places. One morning."
    cards = {
        "title": {
            "sec": 2.2,
            "text": _truncate(title, 26),
            "sub": _truncate(logline, 52),
        },
        "end": {
            "sec": 2.8,
            "text": "Every story has a face." if lang == "en" else (
                "每张脸，都是一个故事。" if lang == "zh" else "每塊面，都有一個故事。"
            ),
            "sub": "AI-generated realistic characters · not a real person",
        },
    }

    style_fragment = str(style.get("style_prompt_fragment") or style.get("notes") or "").strip()
    base_style = BASE_STYLE + (f". Reference style: {_truncate(style_fragment, 220)}" if style_fragment else "")

    return {
        "production": title,
        "source": "local Phase-1 story/script; synthetic characters only",
        "language": lang,
        "aspect": "16:9",
        "resolution": RESOLUTION,
        "fps": FPS,
        "shot_frames": SHOT_FRAMES,
        "shot_seconds": round(SHOT_FRAMES / FPS, 3),
        "shot_count": len(shots),
        "seed_offset": 170000,
        "note": (
            f"{len(shots)} shots ({SHOT_FRAMES} frames / {SHOT_FRAMES / FPS:.2f}s each): "
            "each story scene is split into establish/action/detail/reaction/insert/"
            "over_shoulder/closeup/track camera beats with slow stable motion. "
            "Characters are rendered as lifelike real humans of their stated age/appearance "
            "(natural skin texture, pores, fine lines, realistic hair, authentic wardrobe) "
            "with lively, candid, unposed body language, natural breathing, blinking, gestures "
            "and micro-expressions so they never look stiff or frozen; "
            "synthetic voices and dialogue are matched to each character's age, gender and "
            "appearance. Shorter beats + gentle crossfades keep the film smooth and stable. "
            "No real face from the source photo is animated or cloned."
        ),
        "realism": {
            "photoreal_humans": True,
            "human_details": (
                "age-appropriate natural skin texture, visible pores, fine lines/wrinkles, "
                "realistic hair and eyes, authentic wardrobe"
            ),
            "lively_natural_performance": True,
            "performance": PERFORMANCE_STYLE,
            "voice_matched_to_appearance_age": True,
            "note": "future plans only; existing faith_* plans remain compatible",
        },
        "cast": cast,
        "base_style": base_style,
        "negative_prompt": NEGATIVE,
        "stability": {
            "deshake": True,
            "transition_seconds": 0.3,
            "note": "mild deshake + gentle 0.3s crossfade in assembly; no whip pans or loose shake",
        },
        "shots": shots,
        "cards": cards,
    }


def save_plan(plan: Dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
