"""Stage 2: LOCAL vision -> strict story JSON."""
from __future__ import annotations

from typing import Any, Dict, Optional

from ollama_client import OllamaClient
from prompts import STORY_SYSTEM

DEFAULT_VISION_MODEL = "llava"  # locally installed; override via env/arg


def _defaults(d: Dict[str, Any]) -> Dict[str, Any]:
    d.setdefault("story_found", False)
    d.setdefault("title_suggestion", "")
    d.setdefault("summary", "")
    d.setdefault("setting", {"location": "", "time": "", "atmosphere": ""})
    chars = d.setdefault("characters", [])
    for ch in chars:
        if not isinstance(ch, dict):
            continue
        ch.setdefault("age_range", str(ch.get("age_range") or ch.get("age_years") or ""))
        ch.setdefault("age_years", None)
        ch.setdefault("apparent_gender", "unknown")
        ch.setdefault("voice_profile", {
            "age_class": "adult",
            "tone": "natural",
            "pace": "conversational",
        })
        ch.setdefault("wardrobe", "")
    d.setdefault("key_events", [])
    d.setdefault("conflict", "")
    d.setdefault("tone", "")
    d.setdefault("visual_style_notes", "")
    d.setdefault("language_hints", [])
    d.setdefault("consent_warnings", [])
    d.setdefault("uncertainties", [])
    return d


async def extract_story(
    client: OllamaClient,
    image_path: str,
    *,
    vision_model: Optional[str] = None,
    extra_context: str = "",
    num_gpu: Optional[int] = None,
    keep_alive: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze one photo with a LOCAL vision model; return strict story JSON.

    The photo is used to understand the STORY, not to clone any real person.
    Shared-GPU: num_gpu=0 runs this request on CPU; keep_alive=0s unloads after.
    """
    model = vision_model or DEFAULT_VISION_MODEL
    prompt = (
        "Analyze THIS photo and extract the story it tells. "
        "Output STRICT JSON per the schema. Identify distinct people separately, "
        "and estimate each person's age and apparent gender for voice casting. "
        "Do not invent identity cloning; mark real_person_detected honestly. "
        + (("\nExtra context from user: " + extra_context) if extra_context else "")
    )
    data = await client.generate_json(
        model=model,
        prompt=prompt,
        system=STORY_SYSTEM,
        images=[image_path],
        temperature=0.2,
        num_gpu=num_gpu,
        keep_alive=keep_alive,
    )
    if not isinstance(data, dict):
        raise ValueError(f"Story model did not return a JSON object: {type(data)}")
    return _defaults(data)
