"""Stage 3: LOCAL LLM -> realistic live-action screenplay + 3 localized versions."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from languages import VERSION_KEYS, VERSIONS
from ollama_client import OllamaClient
from plan_builder import FPS, MAX_SHOTS, MIN_SHOTS, SHOT_FRAMES
from prompts import SCRIPT_SYSTEM
from voice_cast import (
    build_voice_cast,
    default_delivery,
    default_voice_profile,
    enrich_cast,
    find_cast_member,
    infer_gender,
    parse_age,
)

DEFAULT_SCRIPT_MODEL = os.environ.get("OLLAMA_SCRIPT_MODEL", "qwen2.5:32b")

LANG_RULE = {
    "mandarin": "Mandarin Chinese, Simplified; natural Chinese/East Asian realistic human faces (synthetic characters)",
    "english": "English; natural Western/European realistic human faces (synthetic characters)",
    "cantonese": "Cantonese (Yue), Traditional Chinese + Cantonese colloquialisms; natural Chinese/East Asian realistic human faces (synthetic characters)",
}

VISUAL_TARGET = (
    "REALISTIC photorealistic live-action humans in real-world locations, lifelike and authentic "
    "with natural skin texture, pores, fine lines, realistic hair and natural imperfections; "
    "synthetic characters only; no robot/CGI/cartoon/airbrushed skin; no cloning real people"
)


async def write_script(
    client: OllamaClient,
    story: Dict[str, Any],
    *,
    style_reference: Optional[str] = None,
    style_json: Optional[Dict[str, Any]] = None,
    script_model: Optional[str] = None,
    target_seconds: float = 60.0,
    num_gpu: Optional[int] = None,
    keep_alive: Optional[str] = None,
) -> Dict[str, Any]:
    model = script_model or DEFAULT_SCRIPT_MODEL
    style = style_json or {}
    # Deterministic local casting gives the LLM a concrete voice palette so it
    # writes dialogue for individuals instead of one generic narrator.
    recommended_cast = build_voice_cast(story)
    payload = {
        "story": story,
        "style_reference_video": style_reference,
        "style_reference_analysis": style,
        "target_seconds": target_seconds,
        "versions_required": VERSION_KEYS,
        "language_rules": LANG_RULE,
        "visual_target": VISUAL_TARGET,
        "voice_casting_rule": (
            "Each named character has their own dialogue and synthetic voice matched to their "
            "apparent age, gender and appearance; write each line in that specific person's "
            "natural spoken voice (age-appropriate words, rhythm and emotion); natural human "
            "delivery with breath and pauses; never robotic or interchangeable; no real-person cloning."
        ),
        "recommended_voice_cast": recommended_cast,
        "appearance_rule": (
            "Represent every character as a lifelike real human of the stated age and appearance: "
            "natural skin texture, pores, fine lines, realistic hair, subtle asymmetry, authentic "
            "wardrobe; never airbrushed/plastic/model-perfect. Keep face-by-language ethnicity."
        ),
        "dialogue_style_by_age": {
            "child": "short simple concrete words, playful curiosity, quick natural rhythm",
            "teen": "casual youthful phrasing, slightly impulsive or shy",
            "young_adult": "relaxed modern conversational speech, natural contractions",
            "adult": "grounded practical words, warmth and work/life experience",
            "older": "slower warmer phrasing, fewer words, gentle pauses, life-worn wisdom; not frail/cartoonish",
        },
        "voice_match_rule": (
            "Spoken lines and synthetic voice must fit the speaker's apparent age, gender, "
            "face and body appearance: age-shaped vocabulary/rhythm and an age-matched natural "
            "human delivery, never interchangeable or robotic."
        ),
        "performance_rule": (
            "Keep the camera steady but make characters lively and natural, never stiff: relaxed "
            "posture, candid gestures, breathing, blinking, expressive eyes, changing facial "
            "expressions, natural head turns and hair/cloth movement. Describe active behavior in "
            "every scene action and visual_prompt; avoid frozen/posed/statue-like people."
        ),
        "editing_rule": (
            f"{MIN_SHOTS}-{MAX_SHOTS} shots total, split scenes into 3-4 camera beats "
            "(establish/action/detail/reaction/insert/over-shoulder/closeup/slow track); "
            f"each shot about {SHOT_FRAMES / FPS:.1f}s ({SHOT_FRAMES} frames at {FPS} fps); "
            "slow stable camera; lively natural human performance; no whip pans, flicker, "
            "morphing or stiff frozen poses."
        ),
    }
    prompt = (
        "Build a realistic live-action film plan + 3 localized versions from this story.\n"
        "STRICT JSON per schema. Match the reference style. Obey face-by-language.\n"
        "Use recommended_voice_cast for speaker IDs and write separate age- and "
        "appearance-matched dialogue for each person, sounding like a real human of that age "
        "with age-shaped words, rhythm and delivery.\n"
        "Describe lifelike human faces and skin (natural texture, pores, fine lines, real hair), "
        "and lively candid body language and expressions (never stiff or frozen).\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    data = await client.generate_json(
        model=model, prompt=prompt, system=SCRIPT_SYSTEM, temperature=0.4, num_ctx=16384,
        num_gpu=num_gpu, keep_alive=keep_alive,
    )
    if not isinstance(data, dict):
        raise ValueError(f"Script model did not return a JSON object: {type(data)}")
    return _normalize(data, style_reference or "", recommended_cast)


def _normalize(
    d: Dict[str, Any], style_ref: str, recommended_cast: Optional[list] = None
) -> Dict[str, Any]:
    d.setdefault("title", "")
    d.setdefault("logline", "")
    d.setdefault("style", {
        "target": "realistic live-action humans in real-world scenes",
        "reference_video": style_ref,
        "notes": "",
        "technical_reference": {},
    })
    if isinstance(d.get("style"), dict):
        d["style"].setdefault("target", "realistic live-action humans in real-world scenes")
        d["style"].setdefault("reference_video", style_ref)
        d["style"].setdefault("notes", "")
        d["style"].setdefault("technical_reference", {})
    d.setdefault("runtime_seconds_target", 60.0)
    d.setdefault("editing_notes", {
        "cut_pace_seconds": [3.0, 4.0],
        "camera": "locked-off or slow stabilized dolly",
        "stability": "deshake + gentle 0.3s crossfade in assembly",
        "music": "local ambient bed, low under dialogue",
        "captions": "burned in locally by ffmpeg; never generated by the video model",
    })
    d.setdefault("character_bible", [])
    d.setdefault("scenes", [])

    rec_by_name: Dict[str, Dict[str, Any]] = {}
    for rc in recommended_cast or []:
        if isinstance(rc, dict) and rc.get("name"):
            rec_by_name.setdefault(str(rc["name"]).strip().lower(), rc)
    for c in d["character_bible"]:
        if not isinstance(c, dict):
            continue
        rec = rec_by_name.get(str(c.get("name") or "").strip().lower(), {})
        look = str(c.get("look") or c.get("appearance") or c.get("wardrobe") or "").strip()
        age = parse_age(
            c.get("age_years"), c.get("age_range"), look, c.get("role"), c.get("notes")
        )
        gender = infer_gender({**c, "look": look})
        if age is None and rec.get("age_years") is not None:
            age = parse_age(rec.get("age_years"))
            c.setdefault("age_range", str(rec.get("age_years")))
        if gender == "unknown" and rec.get("apparent_gender") in {"female", "male"}:
            gender = str(rec["apparent_gender"])
        if not look and rec.get("look"):
            look = str(rec["look"])
        if age is not None:
            c["age_years"] = age
        else:
            c.setdefault("age_years", None)
        if gender in {"female", "male"}:
            c["apparent_gender"] = gender
        else:
            c.setdefault("apparent_gender", "unknown")
        if not look:
            bits = []
            if c.get("age_years"):
                bits.append(f"{c['age_years']}-year-old")
            if c.get("apparent_gender") in {"female", "male"}:
                bits.append(str(c.get("apparent_gender")))
            if c.get("role"):
                bits.append(str(c.get("role")))
            look = " ".join(bits).strip()
        c["look"] = look
        c.setdefault("wardrobe", "")
        base_profile = default_voice_profile(
            c.get("age_years"), str(c.get("apparent_gender") or "unknown")
        )
        profile = c.get("voice_profile")
        if not isinstance(profile, dict):
            profile = {}
        for k, v in base_profile.items():
            profile.setdefault(k, v)
        c["voice_profile"] = profile
        c.setdefault("face_by_version", {
            "mandarin": VERSIONS["mandarin"]["face"],
            "english": VERSIONS["english"]["face"],
            "cantonese": VERSIONS["cantonese"]["face"],
        })
        c["synthetic"] = True

    named_chars = [
        c for c in d["character_bible"]
        if isinstance(c, dict) and str(c.get("name") or "").strip()
    ]
    if named_chars:
        # Re-cast deterministically from the character bible so each voice is
        # genuinely matched to that character's age, gender and appearance.
        d["voice_cast"] = build_voice_cast({"character_bible": named_chars})
    elif recommended_cast:
        d["voice_cast"] = enrich_cast(recommended_cast)
    elif isinstance(d.get("voice_cast"), list) and d.get("voice_cast"):
        d["voice_cast"] = enrich_cast(d["voice_cast"])
    else:
        d["voice_cast"] = build_voice_cast(d)

    versions = d.get("versions") or {}
    fallback_name = next(
        (str(c.get("name")) for c in d["character_bible"] if isinstance(c, dict) and c.get("name")),
        "Narrator",
    )
    for k in VERSION_KEYS:
        v = versions.get(k) or {}
        v.setdefault("language", VERSIONS[k]["language"])
        v.setdefault("face", VERSIONS[k]["face"])
        v.setdefault("dialogue", [])
        v.setdefault("voiceover", [])
        v.setdefault("subtitles", [])
        for line in v["dialogue"]:
            if not isinstance(line, dict):
                continue
            line.setdefault("speaker", fallback_name)
            line.setdefault("emotion", "natural")
            member = find_cast_member(d["voice_cast"], line.get("speaker"))
            member_age = member.get("age_years")
            member_gender = str(member.get("apparent_gender") or "unknown")
            delivery_text = str(line.get("delivery") or "").strip()
            if delivery_text.lower() in {
                "", "natural", "neutral", "normal", "default", "regular",
                "conversational", "natural speech", "自然", "普通", "正常",
            }:
                delivery_text = default_delivery(member_age, member_gender)
            line["delivery"] = delivery_text
            profile = line.get("voice_profile")
            if not isinstance(profile, dict):
                profile = {}
            for pk, pv in default_voice_profile(member_age, member_gender).items():
                profile.setdefault(pk, pv)
            line["voice_profile"] = profile
        for line in v["subtitles"]:
            if isinstance(line, dict):
                line.setdefault("speaker", fallback_name)
        versions[k] = v
    d["versions"] = {k: versions[k] for k in VERSION_KEYS}
    d["ai_generated_notice"] = (
        "AI-generated realistic synthetic characters and voices matched to apparent "
        "age/appearance; not a real person; not deceptive. No real person's face, "
        "identity, or voice is cloned."
    )
    return d
