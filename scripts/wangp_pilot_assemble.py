"""Assemble the photo_01 pilot into one ~95 s Mandarin short film.

Inputs
  output/wangp_pilot_photo_01/shots/s01..s17.mp4   (WanGP, 1280x704, 24 fps)
  output/wangp_pilot_photo_01/voice/manifest.json  (Kokoro lines, 48 kHz)

Output
  output/wangp_pilot_photo_01/FILM_pilot_zh.mp4    (H.264 + AAC, 24 fps)
  output/wangp_pilot_photo_01/assembly.json

Everything is local: ffmpeg + numpy music bed. No cloud, no watermark.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("PILOT_WORK", ROOT / "output/wangp_pilot_photo_01"))
SHOTS = WORK / "shots"
VOICE = WORK / "voice"
CAPS = WORK / "captions"
CARDS = WORK / "cards"
BUILD = WORK / "build"

FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
W, H, FPS = 1280, 704, 24
SR = 48000


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def dur(path: Path) -> float:
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)])
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def compute_timeline(durations: list[float], transition: float) -> tuple[list[float], float]:
    """Start time of each clip in the xfade output, plus total duration."""
    starts = []
    cursor = 0.0
    for i, d in enumerate(durations):
        starts.append(max(0.0, cursor))
        if i < len(durations) - 1:
            cursor = starts[i] + max(0.0, d) - max(0.0, transition)
    total = (starts[-1] + max(0.0, durations[-1])) if durations else 0.0
    return starts, total


def wrap_cn(text: str, width: int = 19, max_lines: int = 2) -> str:
    lines, cur = [], ""
    closing = "，。！？、；：”’）】》"
    i, n = 0, len(text)
    while i < n:
        cur += text[i]
        i += 1
        if len(cur) >= width:
            # never break right before closing punctuation (avoids a lone 。 line)
            while i < n and text[i] in closing:
                cur += text[i]
                i += 1
            if i < n:
                lines.append(cur)
                cur = ""
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        head = lines[: max_lines - 1]
        tail = "".join(lines[max_lines - 1 :])
        lines = head + [tail[: width + 6]]
    return "\n".join(lines)


def wrap_en(text: str, width: int = 38, max_lines: int = 2) -> str:
    """Word-wrap Latin-script captions without splitting words."""
    words = str(text or "").split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= width:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [" ".join(lines[max_lines - 1 :])]
    return "\n".join(lines[:max_lines])


def wrap_caption(text: str, lang: str = "zh") -> str:
    if str(lang or "zh").lower().startswith("en"):
        return wrap_en(text)
    return wrap_cn(text)


def textfile(name: str, text: str) -> Path:
    p = CAPS / name
    p.write_text(text, encoding="utf-8")
    return p


def drawtext(path: Path, *, size: int, color: str, x: str, y: str, box: str = "black@0.0", border: int = 0, spacing: int = 6) -> str:
    return (
        f"drawtext=fontfile={FONT_R}:textfile='{path}':fontcolor={color}:fontsize={size}:"
        f"line_spacing={spacing}:box=1:boxcolor={box}:boxborderw={border}:x={x}:y={y}"
    )


def display_width(text: str) -> float:
    return sum(1.0 if ord(ch) > 127 else 0.55 for ch in text)


def make_card(kind: str, src_shot: Path, text: str, sub: str, seconds: float) -> Path:
    CARDS.mkdir(parents=True, exist_ok=True)
    out = CARDS / f"{kind}.mp4"
    title_txt = textfile(f"{kind}_title.txt", text)
    sub_txt = textfile(f"{kind}_sub.txt", sub)
    lines_txt = textfile(f"{kind}_line.txt", "—" * 8)
    title_size = min(92, max(44, int((W - 140) / max(1.0, display_width(text)))))
    sub_size = min(34, max(22, int((W - 180) / max(1.0, display_width(sub)))))
    vf = (
        f"scale={W}:{H},fps={FPS},gblur=sigma=36,eq=brightness=-0.16:saturation=0.75,"
        f"drawbox=x=0:y=0:w={W}:h={H}:color=black@0.28:t=fill,"
        f"drawtext=fontfile={FONT_B}:textfile='{title_txt}':fontcolor=white:fontsize={title_size}:"
        f"x=(w-tw)/2:y=(h-th)/2-72,"
        f"drawtext=fontfile={FONT_R}:textfile='{lines_txt}':fontcolor=0xE8C07A:fontsize=30:"
        f"x=(w-tw)/2:y=(h-th)/2+40,"
        f"drawtext=fontfile={FONT_R}:textfile='{sub_txt}':fontcolor=white@0.86:fontsize={sub_size}:"
        f"x=(w-tw)/2:y=(h-th)/2+96,"
        f"format=yuv420p"
    )
    p = run([
        "ffmpeg", "-v", "error", "-y", "-stream_loop", "-1", "-i", str(src_shot), "-t", f"{seconds:.3f}",
        "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-r", str(FPS), str(out),
    ])
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-800:])
    return out


def build_music(seconds: float) -> np.ndarray:
    """Original ambient bed, generated locally with numpy (no samples, no cloud)."""
    n = int(SR * seconds)
    t = np.arange(n) / SR
    mix = np.zeros(n)
    beat = 60.0 / 76.0
    bar = 4 * beat
    # A minor 9th / F major 7 / C major 9 / G add9: gentle, hopeful
    chords = [
        [220.00, 261.63, 329.63, 392.00],
        [174.61, 220.00, 261.63, 329.63],
        [130.81, 196.00, 246.94, 329.63],
        [196.00, 246.94, 293.66, 392.00],
    ]
    rng = np.random.default_rng(7)
    for b in range(int(math.ceil(seconds / bar))):
        st, en = b * bar, min(seconds, (b + 1) * bar)
        i0, i1 = int(st * SR), int(en * SR)
        if i1 <= i0:
            continue
        tt = t[i0:i1] - st
        env = np.clip(np.minimum(tt / 1.6, (en - st - tt) / 1.8), 0, 1)
        for f in chords[b % 4]:
            for det in (-0.0015, 0.0, 0.0015):
                mix[i0:i1] += 0.022 * env * np.sin(2 * np.pi * f * (1 + det) * tt + b * 0.4)
        mix[i0:i1] += 0.030 * env * np.sin(2 * np.pi * (chords[b % 4][0] / 2) * tt)
        for k in range(4):
            ks = st + k * beat
            ki, kl = int(ks * SR), int(0.5 * SR)
            if ki + kl > n:
                kl = n - ki
            if kl <= 0:
                continue
            kt = np.arange(kl) / SR
            mix[ki:ki + kl] += 0.016 * np.exp(-kt / 0.35) * np.sin(2 * np.pi * 110 * kt)
    # airy noise, very low
    noise = rng.standard_normal(n) * 0.0012
    mix += noise
    fade = int(2.0 * SR)
    mix[:fade] *= np.linspace(0, 1, fade)
    mix[-fade:] *= np.linspace(1, 0, fade)
    return mix


def build_audio(
    plan: dict,
    manifest: dict,
    total: float,
    shot_start: dict[str, float],
) -> tuple[Path, list[dict]]:
    lines = sorted(manifest["lines"], key=lambda l: (l["shot"], l["n"]))

    timeline = []
    prev_end = 0.0
    for line in lines:
        base_start = shot_start.get(line["shot"], prev_end + 0.18)
        start = max(base_start + float(line["at"]), prev_end + 0.18)
        start = min(start, max(0.0, total - 0.25))
        end = start + float(line["duration_s"])
        timeline.append({**line, "start": round(start, 3), "end": round(end, 3)})
        prev_end = end

    mix = np.zeros(int(SR * total))
    for item in timeline:
        wav = WORK / item["wav"]
        with wave.open(str(wav), "rb") as fh:
            assert fh.getframerate() == SR and fh.getnchannels() == 1, wav
            data = np.frombuffer(fh.readframes(fh.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        # consistent dialogue level: match voiced-frame RMS, then cap the peak
        loud = data[np.abs(data) > 0.005]
        rms = float(np.sqrt((loud**2).mean())) if loud.size else 0.0
        if rms > 1e-5:
            gain = min(8.0, max(0.2, 0.10 / rms))
            data = data * gain
            peak = float(np.max(np.abs(data)))
            if peak > 0.98:
                data *= 0.98 / peak
        i0 = int(item["start"] * SR)
        i1 = min(len(mix), i0 + len(data))
        mix[i0:i1] += data[: i1 - i0]

    music = build_music(len(mix) / SR + 1.0)
    mix[: len(music)] += music[: len(mix)]

    peak = float(np.max(np.abs(mix))) or 1.0
    if peak > 0.97:
        mix *= 0.97 / peak

    out = BUILD / "mix.wav"
    stereo = np.stack([mix, mix], axis=1)
    data = (np.clip(stereo, -1, 1) * 32767).astype("<i2")
    with wave.open(str(out), "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes(data.tobytes())
    return out, timeline


def main() -> int:
    plan = json.loads((WORK / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((VOICE / "manifest.json").read_text(encoding="utf-8"))
    for d in (CAPS, CARDS, BUILD):
        d.mkdir(parents=True, exist_ok=True)

    fps = int(plan.get("fps") or FPS)
    default_frames = int(plan.get("shot_frames") or 121)
    for shot in plan["shots"]:
        shot["duration_s"] = round(float(shot.get("frames") or default_frames) / fps, 3)
    missing = [s["id"] for s in plan["shots"] if not (SHOTS / f"{s['id']}.mp4").exists()]
    if missing:
        raise SystemExit(f"missing shots: {missing}")

    title_sec = float(plan["cards"]["title"]["sec"])
    end_sec = float(plan["cards"]["end"]["sec"])

    title_card = make_card("title", SHOTS / f"{plan['shots'][0]['id']}.mp4",
                           plan["cards"]["title"]["text"], plan["cards"]["title"]["sub"], title_sec)
    end_card = make_card("end", SHOTS / f"{plan['shots'][-1]['id']}.mp4",
                         plan["cards"]["end"]["text"], plan["cards"]["end"]["sub"], end_sec)

    # 1) concat, re-encoded so mixed encoder settings from the renderer can't break the stream.
    # More shots + gentle xfade + mild deshake make the film feel smoother/stable
    # without touching the model or any real person's face.
    order = [title_card] + [SHOTS / f"{s['id']}.mp4" for s in plan["shots"]] + [end_card]
    stability = plan.get("stability", {}) if isinstance(plan.get("stability"), dict) else {}
    transition = float(stability.get("transition_seconds") or 0.0)
    deshake = bool(stability.get("deshake"))
    base = BUILD / "base.mp4"
    durations = [max(0.2, dur(p)) for p in order]
    if transition > 0 and durations:
        transition = min(transition, max(0.0, min(durations) - 0.05))

    if transition > 0:
        cmd = ["ffmpeg", "-v", "error", "-y"]
        for p in order:
            cmd += ["-i", str(p.resolve())]
        parts = []
        for i, d in enumerate(durations):
            stable = "deshake=rx=16:ry=16:edge=mirror," if deshake else ""
            parts.append(
                f"[{i}:v]{stable}scale={W}:{H},setsar=1,fps={fps},format=yuv420p,"
                f"trim=duration={max(0.2, d):.3f},setpts=PTS-STARTPTS[v{i}]"
            )
        label = "v0"
        prev_duration = durations[0]
        for i in range(1, len(order)):
            # xfade offset is when the transition starts on the accumulated clip.
            offset = max(0.0, prev_duration - transition)
            out = f"x{i}"
            parts.append(
                f"[{label}][v{i}]xfade=transition=fade:duration={transition:.3f}:"
                f"offset={offset:.3f}[{out}]"
            )
            prev_duration = prev_duration + durations[i] - transition
            label = out
        cmd += [
            "-filter_complex", ";".join(parts),
            "-map", f"[{label}]", "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(fps),
            str(base),
        ]
        p = run(cmd)
        if p.returncode != 0:
            # Fall back to a hard-cut concat rather than blocking the whole film.
            print("[asm] xfade failed; falling back to hard cuts", flush=True)
            transition = 0.0

    if transition <= 0:
        lst = BUILD / "concat.txt"
        with lst.open("w", encoding="utf-8") as fh:
            for p in order:
                fh.write(f"file '{p.resolve()}'\n")
        vf = "scale={}:{},setsar=1,fps={},format=yuv420p".format(W, H, fps)
        if deshake:
            vf = f"deshake=rx=16:ry=16:edge=mirror,{vf}"
        p = run([
            "ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
            "-vf", vf,
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(fps),
            "-an", str(base),
        ])
        if p.returncode != 0:
            raise SystemExit(p.stderr[-1500:])

    # Timeline follows the actual xfade overlaps so audio, captions and clips stay in sync.
    starts, total = compute_timeline(durations, transition)
    shot_ids = [s["id"] for s in plan["shots"]]
    shot_start = {sid: starts[i + 1] for i, sid in enumerate(shot_ids)}
    shot_end = {sid: starts[i + 1] + durations[i + 1] for i, sid in enumerate(shot_ids)}
    endcard_start = starts[-1]
    print(
        f"[asm] title={title_sec:.2f}s shots={len(plan['shots'])} "
        f"({sum(durations[1:-1]):.2f}s total, {durations[1]:.2f}s/shot) end={end_sec:.2f}s "
        f"xfade={transition:.2f}s total={total:.2f}s",
        flush=True,
    )

    # 2) audio timeline
    audio, timeline = build_audio(plan, manifest, total, shot_start)

    # 3) captions + lower thirds
    filters = []
    cast = {c["id"]: c for c in plan["cast"]}
    caption_lang = str(plan.get("language") or "zh")
    for i, item in enumerate(timeline, 1):
        c = cast[item["who"]]
        body = textfile(f"cap_{i:02d}_body.txt", wrap_caption(item["text"], caption_lang))
        name = textfile(f"cap_{i:02d}_name.txt", c["name"])
        # Keep the caption visible for the whole spoken line even when a line
        # slightly crosses a gentle xfade boundary (audio is scheduled with a
        # 0.18 s gap, so captions never collide with the next line).
        a = item["start"]
        b = min(item["end"] + 0.12, endcard_start)
        filters.append(drawtext(name, size=30, color=c["color"], x="(w-tw)/2", y=f"h-238", box="black@0.55", border=12).replace("drawtext=", f"drawtext=enable='between(t,{a:.2f},{b:.2f})':", 1))
        filters.append(drawtext(body, size=40, color="white", x="(w-tw)/2", y=f"h-186", box="black@0.55", border=16).replace("drawtext=", f"drawtext=enable='between(t,{a:.2f},{b:.2f})':", 1))

    seen = set()
    for item in timeline:
        cid = item["who"]
        if cid in seen or cid == "narrator":
            continue
        seen.add(cid)
        c = cast[cid]
        ntxt = textfile(f"lt_{cid}_name.txt", f"{c['name']}")
        rtxt = textfile(f"lt_{cid}_role.txt", c["role"])
        a = item["start"]
        b = min(a + 3.2, shot_end[item["shot"]])
        filters.append(drawtext(ntxt, size=40, color=c["color"], x="56", y="58", box="black@0.55", border=14).replace("drawtext=", f"drawtext=enable='between(t,{a:.2f},{b:.2f})':", 1))
        filters.append(drawtext(rtxt, size=26, color="white@0.9", x="56", y="112", box="black@0.45", border=12).replace("drawtext=", f"drawtext=enable='between(t,{a:.2f},{b:.2f})':", 1))

    vf = (",".join(filters) + ",format=yuv420p") if filters else "format=yuv420p"
    captioned = BUILD / "captioned.mp4"
    print(f"[asm] drawing {len(filters)} overlays", flush=True)
    p = run([
        "ffmpeg", "-v", "error", "-y", "-i", str(base), "-vf", vf,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
        str(captioned),
    ])
    if p.returncode != 0:
        raise SystemExit("captions failed:\n" + p.stderr[-2500:])

    # 4) mux + broadcast loudness
    lang = str(plan.get("language") or "zh").strip() or "zh"
    final = WORK / f"FILM_pilot_{lang}.mp4"
    p = run([
        "ffmpeg", "-v", "error", "-y", "-i", str(captioned), "-i", str(audio),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "48000",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-t", f"{total:.3f}", "-movflags", "+faststart", str(final),
    ])
    if p.returncode != 0:
        raise SystemExit("mux failed:\n" + p.stderr[-2000:])

    info = {
        "film": str(final),
        "duration_s": round(dur(final), 2),
        "resolution": f"{W}x{H}",
        "fps": FPS,
        "shots": len(plan["shots"]),
        "cast": [c["name"] for c in plan["cast"]],
        "voices": {c["id"]: {"name": c["name"], "speaker_id": c["voice_sid"], "speed": c["voice_speed"]} for c in plan["cast"]},
        "lines": timeline,
        "cloud_used": False,
        "lip_sync": False,
        "synthetic_voice": True,
        "synthetic_cast": True,
        "real_faces_used": False,
        "watermark": False,
        "music": "original numpy ambient bed, generated locally",
        "engine": "WanGP 21.01 + Wan2.2 TI2V-5B (local) + Kokoro-82M-v1.1-zh / sherpa-yue (local)",
        "language": lang,
        "stability": {
            "deshake": bool(stability.get("deshake")),
            "transition_seconds": round(transition, 3),
            "shot_count": len(plan["shots"]),
            "shot_frames": default_frames,
            "shot_seconds": round(default_frames / fps, 3),
        },
    }
    (WORK / "assembly.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[asm] done: {final}  {info['duration_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
