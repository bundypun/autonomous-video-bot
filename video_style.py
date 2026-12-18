"""Local technical style probe for a reference video.

This does not upload anything and does not clone identities. It reads the
reference video with ffmpeg/ffprobe and reports measurable directing cues:
aspect, frame rate, cut cadence, colour statistics and speech density. Those
facts are merged into the script prompt so the generated screenplay matches the
reference's pacing and realism instead of guessing.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


def _run(cmd: List[str], *, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 2) if values else None


def probe_video_style(path: str) -> Optional[Dict[str, Any]]:
    """Return measurable style facts, or None if ffmpeg cannot inspect the file."""
    p = Path(os.path.expanduser(path))
    if not p.is_file() or not shutil.which("ffmpeg"):
        return None

    try:
        probe = _run([
            FFPROBE, "-v", "error", "-show_entries",
            "format=duration:stream=index,codec_type,width,height,avg_frame_rate",
            "-of", "json", str(p),
        ])
        meta = json.loads(probe.stdout or "{}")
    except Exception:
        meta = {}

    duration = None
    try:
        duration = float(meta.get("format", {}).get("duration") or 0.0) or None
    except Exception:
        duration = None

    width = height = None
    fps = None
    for s in meta.get("streams", []):
        if s.get("codec_type") == "video":
            width = int(s.get("width") or 0) or None
            height = int(s.get("height") or 0) or None
            fr = str(s.get("avg_frame_rate") or "0/1")
            if "/" in fr:
                num, den = fr.split("/", 1)
                try:
                    fps = round(float(num) / float(den), 3)
                except Exception:
                    fps = None
            break

    aspect = None
    if width and height:
        aspect = "16:9" if abs(width / height - 16 / 9) < 0.05 else (
            "9:16" if abs(width / height - 9 / 16) < 0.05 else f"{width}:{height}"
        )

    # Scene cut timestamps. Select is escaped for ffmpeg's filter parser.
    cuts: List[float] = []
    try:
        r = _run([
            FFMPEG, "-v", "info", "-i", str(p),
            "-vf", "select=gt(scene\\,0.12),showinfo", "-an", "-f", "null", "-",
        ], timeout=240)
        cuts = sorted({
            round(float(x), 3)
            for x in re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", r.stderr or "")
        })
    except Exception:
        cuts = []

    cuts = [t for t in cuts if duration is None or 0 < t < duration]
    shot_lengths = []
    if cuts:
        prev = 0.0
        for t in cuts:
            shot_lengths.append(t - prev)
            prev = t
        if duration:
            shot_lengths.append(max(0.0, duration - prev))
    avg_shot = _mean(shot_lengths)
    med_shot = None
    if shot_lengths:
        ordered = sorted(shot_lengths)
        mid = len(ordered) // 2
        med_shot = round(ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2, 2)

    # Colour statistics from sparse frames (cheap, no image upload).
    ys: List[float] = []
    us: List[float] = []
    vs: List[float] = []
    sats: List[float] = []
    try:
        r = _run([
            FFMPEG, "-v", "error", "-i", str(p),
            "-vf", "fps=1/5,signalstats,metadata=print:file=-",
            "-f", "null", "-",
        ], timeout=240)
        text = r.stdout + "\n" + r.stderr
        for line in text.splitlines():
            if "signalstats." not in line or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip().split(".")[-1]
            try:
                num = float(val.strip())
            except Exception:
                continue
            if key == "YAVG":
                ys.append(num)
            elif key == "UAVG":
                us.append(num)
            elif key == "VAVG":
                vs.append(num)
            elif key == "SATAVG":
                sats.append(num)
    except Exception:
        pass
    colour = {
        "luma_yavg": _mean(ys),
        "uavg": _mean(us),
        "vavg": _mean(vs),
        "saturation_avg": _mean(sats),
    }

    # Speech density: near-continuous dialogue is a useful editing cue.
    speech_ratio = None
    silence_ranges: List[Dict[str, float]] = []
    try:
        r = _run([
            FFMPEG, "-v", "info", "-i", str(p),
            "-af", "silencedetect=noise=-38dB:d=0.4", "-f", "null", "-",
        ], timeout=240)
        text = r.stderr or ""
        starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", text)]
        ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", text)]
        total_silence = 0.0
        for i, st in enumerate(starts):
            en = ends[i] if i < len(ends) else (duration or st)
            total_silence += max(0.0, en - st)
            silence_ranges.append({"start": round(st, 2), "end": round(en, 2)})
        if duration:
            speech_ratio = round(max(0.0, min(1.0, 1 - total_silence / duration)), 3)
    except Exception:
        pass

    bits = []
    if width and height and aspect:
        bits.append(f"{width}x{height} {aspect}")
    if fps:
        bits.append(f"{fps:g}fps")
    if avg_shot and math.isfinite(avg_shot):
        bits.append(f"live-action montage, new cut about every {avg_shot:.1f}s")
    else:
        bits.append("live-action documentary framing")
    if speech_ratio is not None:
        bits.append("dialogue-driven, near-continuous natural speech" if speech_ratio > 0.8 else "speech with breathing room")
    cu, cv = colour.get("uavg"), colour.get("vavg")
    if cu is not None and cv is not None and cv > cu + 15:
        bits.append("cool blue-violet grade with warm practical lights")
    sat = colour.get("saturation_avg")
    if sat is not None:
        bits.append("muted natural saturation" if sat < 28 else "rich but natural colour")
    bits.append("authentic locations, real skin texture, handheld realism, no generated on-screen text")

    return {
        "reference_video": str(p),
        "duration_seconds": round(duration, 3) if duration else None,
        "width": width,
        "height": height,
        "fps": fps,
        "aspect_ratio": aspect,
        "cut_count": len(cuts),
        "cut_times_seconds": cuts[:60],
        "average_shot_seconds": avg_shot,
        "median_shot_seconds": med_shot,
        "colour": colour,
        "speech_ratio": speech_ratio,
        "silence_ranges_seconds": silence_ranges[:20],
        "style_prompt_fragment": ", ".join(bits),
        "analysis_method": "local ffmpeg/ffprobe technical probe; no cloud, no identity cloning",
    }
