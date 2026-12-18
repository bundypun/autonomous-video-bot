"""Orchestration.

run_phase1  -> REAL today: local vision story + local 3-language photoreal script.
run_full    -> honest end-to-end; BLOCKED stages raise / are reported, never faked.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from adapters.lipsync import BlockedLipSyncBackend, LipSyncBackend
from adapters.tts import BlockedTTSBackend, TTSBackend
from adapters.video import BlockedVideoBackend, VideoBackend
from languages import VERSION_KEYS, VERSIONS
from ollama_client import OllamaClient
from script import write_script
from story import extract_story
from style import DEFAULT_STYLE_REFERENCE, analyze_style_reference

OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "output"))
VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "llava")
SCRIPT_MODEL = os.environ.get("OLLAMA_SCRIPT_MODEL", "qwen2.5:32b")


@dataclass
class Phase1Result:
    ok: bool
    story: Dict[str, Any] = field(default_factory=dict)
    script: Dict[str, Any] = field(default_factory=dict)
    style: Optional[Dict[str, Any]] = None
    artifacts: List[str] = field(default_factory=list)
    # honest film status
    film_generated: bool = False
    film_status: str = "blocked"
    film_blocked_reason: str = ""
    blocked_stages: List[str] = field(default_factory=list)
    versions_ready_as_script: List[str] = field(default_factory=lambda: list(VERSION_KEYS))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


async def run_phase1(
    image_path: str,
    *,
    client: Optional[OllamaClient] = None,
    style_reference: Optional[str] = None,
    extra_context: str = "",
    out_dir: Optional[Path] = None,
) -> Phase1Result:
    client = client or OllamaClient()
    out_dir = out_dir or OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    style_ref = style_reference or DEFAULT_STYLE_REFERENCE

    # 2) local vision story analysis
    story = await extract_story(
        client, image_path, vision_model=VISION_MODEL, extra_context=extra_context
    )

    # optional local style matching (best-effort)
    style = await analyze_style_reference(client, style_ref, vision_model=VISION_MODEL)

    # 3) local 3-language photoreal screenplay
    script = await write_script(
        client, story, style_reference=style_ref, style_json=style,
        script_model=SCRIPT_MODEL,
    )

    artifacts: List[str] = []
    story_p = out_dir / "story.json"
    script_p = out_dir / "script.json"
    story_p.write_text(json.dumps(story, ensure_ascii=False, indent=2), encoding="utf-8")
    script_p.write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts += [str(story_p), str(script_p)]
    if style is not None:
        style_p = out_dir / "style_reference.json"
        style_p.write_text(json.dumps(style, ensure_ascii=False, indent=2), encoding="utf-8")
        artifacts.append(str(style_p))

    return Phase1Result(
        ok=True,
        story=story,
        script=script,
        style=style,
        artifacts=artifacts,
        film_generated=False,
        film_status="blocked",
        film_blocked_reason=(
            "No LOCAL video-generation, lip-sync, or TTS backend is installed; "
            "cloud is disabled. Phase-1 produces the real local script + story; "
            "film rendering requires installing open-source local backends."
        ),
        blocked_stages=["video_generation", "voiceover_tts", "lip_sync", "assembly"],
    )


async def run_full(
    image_path: str,
    *,
    video_backend: Optional[VideoBackend] = None,
    tts_backend: Optional[TTSBackend] = None,
    lipsync_backend: Optional[LipSyncBackend] = None,
    style_reference: Optional[str] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Honest end-to-end. Phase-1 runs; blocked stages are reported, never faked."""
    video_backend = video_backend or BlockedVideoBackend()
    tts_backend = tts_backend or BlockedTTSBackend()
    lipsync_backend = lipsync_backend or BlockedLipSyncBackend()

    p1 = await run_phase1(image_path, style_reference=style_reference, out_dir=out_dir)
    result = p1.to_dict()
    result["video_backend"] = getattr(video_backend, "name", type(video_backend).__name__)
    result["tts_backend"] = getattr(tts_backend, "name", type(tts_backend).__name__)
    result["lipsync_backend"] = getattr(lipsync_backend, "name", type(lipsync_backend).__name__)

    # Attempt blocked stages honestly -> capture reason, do NOT fake output.
    notes: List[str] = []
    for stage in p1.blocked_stages:
        notes.append(f"{stage}: blocked (no local backend; cloud disabled; nothing faked)")
    result["stage_notes"] = notes
    result["versions"] = {k: VERSIONS[k] for k in VERSION_KEYS}
    return result
