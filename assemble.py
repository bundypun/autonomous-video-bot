"""Stage 7: assemble scenes + audio + subtitles with LOCAL ffmpeg.

Real code, but it can only run once scene clips + audio exist (i.e., after a
local video backend + local TTS + local lip-sync are installed). We never
synthesize placeholder media to fake a finished film.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


def _concat_list(clips: List[Path], listfile: Path) -> None:
    with open(listfile, "w", encoding="utf-8") as f:
        for c in clips:
            f.write(f"file '{c.as_posix()}'\n")


def concat_and_mux(
    clips: List[Path],
    audio: Optional[Path],
    out_path: Path,
    *,
    subtitles: Optional[Path] = None,
    fps: int = 24,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Concatenate video clips, normalize, mux audio, optional soft subs -> mp4."""
    if not clips:
        raise ValueError("No input clips to assemble")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        listfile = Path(td) / "concat.txt"
        _concat_list(clips, listfile)

        # ---- inputs ----
        cmd = [FFMPEG, "-y", "-v", "error",
               "-f", "concat", "-safe", "0", "-i", str(listfile)]
        if audio is not None:
            cmd += ["-i", str(audio)]
        if subtitles is not None:
            cmd += ["-i", str(subtitles)]

        # ---- output options ----
        vf = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
              f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps}")
        cmd += ["-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-shortest"]
        else:
            cmd += ["-an"]
        if subtitles is not None:
            cmd += ["-c:s", "mov_text"]
        cmd += [str(out_path)]
        subprocess.run(cmd, check=True)
    return out_path
