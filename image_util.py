"""Small image/video helpers using local ffmpeg. No network."""
from __future__ import annotations

import os
import shutil
import subprocess

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def extract_frame(video_path: str, out_path: str, at_seconds: float = 1.0) -> str:
    """Extract a single frame from a local video. Returns out_path."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    subprocess.run(
        [FFMPEG, "-y", "-v", "error", "-ss", str(at_seconds),
         "-i", video_path, "-frames:v", "1", out_path],
        check=True,
    )
    return out_path


def probe(video_path: str) -> str:
    """Return ffprobe stream/format summary as text."""
    r = subprocess.run(
        [FFPROBE, "-v", "error", "-show_format", "-show_streams", video_path],
        capture_output=True, text=True, check=True,
    )
    return r.stdout
