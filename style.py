"""Style matching against a LOCAL reference video.

Two local signals are combined:
  1. ffmpeg/ffprobe technical probe (aspect, fps, cut cadence, colour, speech)
  2. optional local Ollama vision analysis of sampled frames

Nothing is uploaded. We never clone real people from the reference. The default
reference is the user-supplied WhatsApp video, not the old missing file.
"""
from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Optional

from image_util import extract_frame, ffmpeg_available
from ollama_client import OllamaClient
from prompts import STYLE_SYSTEM
from video_style import probe_video_style

DEFAULT_STYLE_REFERENCE = os.environ.get(
    "STYLE_REFERENCE",
    os.path.expanduser("~/Downloads/WhatsApp Video 2026-12-12 at 3.25.30 PM.mp4"),
)


async def analyze_style_reference(
    client: OllamaClient,
    reference_video: Optional[str] = None,
    *,
    vision_model: str = "llava",
    at_seconds: float = 1.0,
    sample_seconds: Optional[List[float]] = None,
) -> Optional[Dict[str, Any]]:
    """Return realistic-live-action style JSON, or None if unavailable."""
    ref = os.path.expanduser(reference_video or DEFAULT_STYLE_REFERENCE)
    if not ref or not os.path.exists(ref):
        return None

    technical = probe_video_style(ref) if ffmpeg_available() else None
    visual: Dict[str, Any] = {}
    frames: List[str] = []
    td = None
    try:
        if ffmpeg_available():
            td = tempfile.TemporaryDirectory()
            samples = sample_seconds or [1.0, max(1.0, (technical or {}).get("duration_seconds") or 0.0) / 2]
            for i, sec in enumerate(samples):
                out = os.path.join(td.name, f"style_frame_{i}.jpg")
                frame = extract_frame(ref, out, float(sec))
                if frame:
                    frames.append(frame)
        if frames:
            data = await client.generate_json(
                model=vision_model,
                prompt=(
                    "Analyze these reference frames for realistic live-action style. "
                    "Describe people, lighting, colour, camera, texture and cut pace. "
                    "Do NOT identify or clone any real person. Output strict JSON per schema."
                ),
                system=STYLE_SYSTEM,
                images=frames,
                temperature=0.2,
                num_gpu=0,           # shared-GPU safe: CPU only
                keep_alive="0s",     # unload model immediately
            )
            if isinstance(data, dict):
                visual = data
    except Exception:
        visual = {}
    finally:
        if td is not None:
            try:
                td.cleanup()
            except Exception:
                pass

    if not technical and not visual:
        return None

    merged: Dict[str, Any] = dict(technical or {})
    merged.update(visual)
    merged.setdefault("realism_level", "photoreal live-action")
    merged.setdefault("style_prompt_fragment", "realistic live-action humans, real-world locations, natural light, authentic texture")
    merged.setdefault("stability", "locked-off or slow stabilized camera; no whip pans or loose shake")
    merged["reference_video"] = ref
    merged["analysis_source"] = (
        "local ffmpeg technical probe + local Ollama vision" if visual else
        "local ffmpeg technical probe (Ollama vision unavailable)"
    )
    return merged
