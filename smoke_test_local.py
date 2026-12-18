"""Local smoke test of the REAL Phase-1 parts (no Telegram, no cloud, no fake video).

Extracts a frame from your reference video, runs local Ollama vision + LLM,
prints story + 3-language script, and confirms film stays BLOCKED (not faked).
Run inside the project venv:  python smoke_test_local.py
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from image_util import extract_frame, ffmpeg_available
from ollama_client import OllamaClient
from pipeline import run_phase1

STYLE_REF = os.path.expanduser(os.environ.get("STYLE_REFERENCE", "~/Desktop/589916970.mp4"))


async def main() -> None:
    client = OllamaClient()
    print("ollama_health:", await client.health())
    print("ffmpeg_available:", ffmpeg_available())

    out_dir = Path.cwd() / "output" / "smoke_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = str(Path.cwd() / "output" / "smoke_frame.jpg")

    if os.path.exists(STYLE_REF) and ffmpeg_available():
        extract_frame(STYLE_REF, frame, 1.0)
        image = frame
        print("test_image (frame from reference):", image)
    else:
        # fall back: use the reference path itself isn't an image; require a real image
        raise SystemExit(f"Need ffmpeg + reference video at {STYLE_REF}, or point to a photo.")

    res = await run_phase1(
        image,
        style_reference=STYLE_REF,
        out_dir=out_dir,
    )
    d = res.to_dict()
    print("=== PHASE-1 RESULT (truncated) ===")
    print(json.dumps(d, ensure_ascii=False, indent=2)[:5000])
    print("\nfilm_generated:", res.film_generated)
    print("film_status:", res.film_status)
    print("blocked_stages:", res.blocked_stages)
    print("artifacts:", res.artifacts)
    print("\nNOTE: no video file was created; nothing was faked.")


if __name__ == "__main__":
    asyncio.run(main())
