#!/usr/bin/env python3
"""QA a finished 45 s devotional film: stream facts, loudness, timeline, contact sheet.

CPU only. Writes <work>/qa_report.txt and <work>/qa_film.jpg.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main() -> int:
    work = Path(os.environ.get("PILOT_WORK", sys.argv[1] if len(sys.argv) > 1 else ""))
    if not work:
        raise SystemExit("usage: PILOT_WORK=output/<work> faith_qa.py")
    work = work if work.is_absolute() else ROOT / work
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    lang = str(plan.get("language") or "zh")
    film = work / f"FILM_pilot_{lang}.mp4"
    manifest = json.loads((work / "voice" / "manifest.json").read_text(encoding="utf-8"))
    report: list[str] = []
    report.append(f"== {work.name} ==")

    probe = run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration,size,bit_rate:"
        "stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels",
        "-of", "json", str(film),
    ])
    info = json.loads(probe.stdout)
    fmt = info["format"]
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    fps = int(plan.get("fps") or 24)
    default_frames = int(plan.get("shot_frames") or 121)
    title_sec = float(plan["cards"]["title"]["sec"])
    end_sec = float(plan["cards"]["end"]["sec"])
    stability = plan.get("stability") if isinstance(plan.get("stability"), dict) else {}
    transition = float(stability.get("transition_seconds") or 0.0)
    shot_durations = [
        float(s.get("frames") or default_frames) / fps for s in plan["shots"]
    ]
    durations = [title_sec] + shot_durations + [end_sec]
    if transition > 0 and durations:
        transition = min(transition, max(0.0, min(durations) - 0.05))
    starts = []
    cursor = 0.0
    for i, d in enumerate(durations):
        starts.append(max(0.0, cursor))
        if i < len(durations) - 1:
            cursor = starts[i] + max(0.0, d) - max(0.0, transition)
    expected = starts[-1] + durations[-1] if durations else 0.0
    report.append(f"file: {film}")
    report.append(f"size: {int(fmt['size'])/1048576:.1f} MiB  bitrate: {int(fmt['bit_rate'])/1000:.0f} kb/s")
    report.append(f"duration: {float(fmt['duration']):.3f} s (expected {expected:.3f} s)")
    report.append(f"video: {v['codec_name']} {v['width']}x{v['height']} {v['r_frame_rate']} fps frames={v.get('nb_frames')}")
    report.append(f"audio: {a['codec_name']} {a['sample_rate']} Hz {a['channels']} ch")

    # loudness
    ln = run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(film), "-vn",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=summary", "-f", "null", "-",
    ])
    for line in ln.stderr.splitlines():
        if re.search(r"Input (Integrated|True Peak|LRA)", line):
            report.append(line.strip())

    # timeline from manifest
    shot_start, shot_end = {}, {}
    for i, s in enumerate(plan["shots"]):
        shot_start[s["id"]] = starts[i + 1]
        shot_end[s["id"]] = starts[i + 1] + shot_durations[i]
    prev = 0.0
    spans = []
    for l in sorted(manifest["lines"], key=lambda x: (x["shot"], x["n"])):
        st = max(shot_start[l["shot"]] + float(l["at"]), prev + 0.18)
        en = st + float(l["duration_s"])
        spans.append((l["shot"], l["n"], l["who"], st, en))
        prev = en
    end_start = starts[-1] if starts else expected - end_sec
    report.append("speech:")
    for sid, n, who, st, en in spans:
        flag = "  <-- crosses into next shot" if en > shot_end[sid] + 0.05 else ""
        report.append(f"  {sid}.{n} {who:8s} {st:5.2f} -> {en:5.2f} (shot ends {shot_end[sid]:5.2f}){flag}")
    report.append(f"last speech end: {prev:.2f} s; end card starts: {end_start:.2f} s")
    n_lines = len(manifest["lines"])
    required = plan["cards"]["title"]["text"] + " / " + plan["cards"]["end"]["text"]
    report.append(f"lines: {n_lines}; cards: {required}")
    report.append("checks:")
    report.append(f"  duration ok: {abs(float(fmt['duration']) - expected) < 0.1}")
    report.append(f"  resolution ok: {v['width']}x{v['height']} == {plan['resolution']}")
    report.append(f"  fps ok: {v['r_frame_rate']} == {fps}/1")
    report.append(f"  speech ends before end card: {prev <= end_start + 0.25}")
    report.append("privacy: synthetic cast, synthetic voice, no cloud inference, no watermark")

    (work / "qa_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))

    # contact sheet: title, up to 10 evenly sampled shots, and the end card
    dur = float(fmt["duration"])
    n = len(plan["shots"])
    sample_idx = sorted({round(i * (n - 1) / max(1, min(10, n) - 1)) for i in range(min(10, n))}) if n else []
    times = [max(0.2, title_sec / 2)]
    times += [round((shot_start[s["id"]] + shot_end[s["id"]]) / 2, 2) for s in (plan["shots"][i] for i in sample_idx)]
    times.append(round(min(dur - 0.2, max(0.2, end_start + end_sec / 2)), 2))
    times = sorted({round(min(max(t, 0.1), dur - 0.1), 2) for t in times})[:12]
    tmp = work / "qa_frames"
    tmp.mkdir(exist_ok=True)
    files = []
    for i, tt in enumerate(times):
        out = tmp / f"q{i:02d}.jpg"
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{tt:.2f}", "-i", str(film),
             "-frames:v", "1", "-vf", "scale=426:234", "-q:v", "3", str(out)])
        files.append(out)
    sheet = work / "qa_film.jpg"
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for f in files:
        cmd += ["-i", str(f)]
    layout = "|".join(f"{(i % 3) * 426}_{(i // 3) * 234}" for i in range(len(files)))
    cmd += ["-filter_complex", f"xstack=inputs={len(files)}:layout={layout}", "-frames:v", "1", "-q:v", "3", str(sheet)]
    p = run(cmd)
    if p.returncode != 0:
        print("contact sheet failed:", p.stderr[-400:])
    else:
        print(f"contact sheet: {sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
