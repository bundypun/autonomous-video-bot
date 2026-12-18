"""Build shot-rich character-story shorts from existing local rendered clips.

This stage needs NO GPU: it reuses existing Wan2.2/WanGP clips and only runs
local TTS + ffmpeg. It fixes the old workflow's weaknesses:

  * one voice per photo -> one distinct synthetic voice per character
  * one generic line -> separate localized dialogue for each speaker
  * one looped clip -> several camera beats (in/out/pan/detail) with xfade
  * shaky motion -> mild deshake and slow, stable zoom moves

Nothing is faked: if a required script/clip/voice model is missing, that item is
reported honestly and no output is claimed.
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from voice_cast import default_delivery, delivery_speed_factor  # noqa: E402

OUT = ROOT / "output" / "video_tasks"
KOKORO = ROOT / "backends" / "sherpa-tts" / "kokoro-multi-lang-v1_1"
YUE_DIR = ROOT / "backends" / "sherpa-tts" / "vits-cantonese-hf-xiaomaiiwn"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SR = 48000
FPS = 24
TITLE_SEC = 2.2
BEAT_SEC = 3.6
END_SEC = 2.8
MAX_LINES = 4
TRANSITION = 0.25


def run(cmd: List[str], **kw: Any) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def dur(p: Path) -> float:
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(p)])
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def dims(p: Path) -> Tuple[int, int]:
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(p)])
    try:
        w, h = [int(x.strip()) for x in r.stdout.strip().split("x")[:2]]
        return w, h
    except Exception:
        return 704, 1280


def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    data = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(data.tobytes())


def build_kokoro(lang: str) -> sherpa_onnx.OfflineTts:
    is_en = lang == "en"
    fsts = [] if is_en else ["phone-zh.fst", "date-zh.fst", "number-zh.fst"]
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(KOKORO / "model.onnx"),
                voices=str(KOKORO / "voices.bin"),
                tokens=str(KOKORO / "tokens.txt"),
                data_dir=str(KOKORO / "espeak-ng-data"),
                dict_dir=str(KOKORO / "dict"),
                lexicon=",".join(str(KOKORO / f) for f in ("lexicon-us-en.txt", "lexicon-zh.txt")),
            ),
            num_threads=8,
            provider="cpu",
        ),
        rule_fsts=",".join(str(KOKORO / f) for f in fsts),
        max_num_sentences=1,
    )
    return sherpa_onnx.OfflineTts(cfg)


def build_yue() -> sherpa_onnx.OfflineTts:
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(YUE_DIR / "vits-cantonese-hf-xiaomaiiwn.onnx"),
                lexicon=str(YUE_DIR / "lexicon.txt"),
                tokens=str(YUE_DIR / "tokens.txt"),
            ),
            num_threads=4,
            provider="cpu",
        ),
        rule_fsts=str(YUE_DIR / "rule.fst"),
        max_num_sentences=1,
    )
    return sherpa_onnx.OfflineTts(cfg)


def simple_zh(text: str) -> str:
    try:
        from opencc import OpenCC
        return OpenCC("t2s").convert(text)
    except Exception:
        return text


def synthesize(
    text: str,
    member: Dict[str, Any],
    lang: str,
    raw: Path,
    out: Path,
    kokoro: Optional[sherpa_onnx.OfflineTts],
    yue: Optional[sherpa_onnx.OfflineTts],
    *,
    emotion: str = "",
    delivery: str = "",
) -> bool:
    backend = str(member.get("voice_backend") or ("sherpa-yue" if lang == "yue" else "kokoro"))
    base_speed = float(member.get("voice_speed") or 0.98)
    speed = round(max(0.78, min(1.18, base_speed * delivery_speed_factor(emotion, delivery))), 3)
    pitch = float(member.get("yue_pitch") or 1.0)
    if backend == "sherpa-yue" or lang == "yue":
        if yue is None:
            return False
        audio = yue.generate(text, sid=0, speed=speed)
    else:
        if kokoro is None:
            return False
        raw_sid = member.get("voice_sid")
        sid = int(raw_sid) if raw_sid is not None else 13
        audio = kokoro.generate(simple_zh(text) if lang == "zh" else text, sid=sid, speed=speed)
    write_wav(raw, np.array(audio.samples, dtype=np.float32), audio.sample_rate)

    parts = []
    if abs(pitch - 1.0) > 0.02:
        parts.append(f"asetrate={SR}*{pitch:.4f},aresample={SR},atempo={1/pitch:.4f}")
    parts += ["highpass=f=70", "lowpass=f=15000"]
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af", ",".join(parts),
             "-ar", str(SR), "-ac", "1", str(out)])
    return p.returncode == 0 and dur(out) > 0.2


def fit_voice(src: Path, dst: Path, target: float) -> bool:
    d = dur(src)
    if d <= 0:
        return False
    parts = []
    if d > target:
        parts.append(f"atempo={min(1.5, d / target):.5f}")
    parts += [
        "apad", "loudnorm=I=-17:TP=-2:LRA=11",
        "afade=t=in:st=0:d=0.04",
        f"afade=t=out:st={max(0.1, target - 0.10):.3f}:d=0.10",
    ]
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", ",".join(parts),
             "-ar", str(SR), "-ac", "1", "-t", f"{target:.3f}", str(dst)])
    return p.returncode == 0 and dst.exists()


def wrap(text: str, *, cjk: bool, width: int = 18, max_lines: int = 2) -> str:
    text = str(text or "").strip()
    if not cjk and len(text) <= 36:
        return text
    words, lines, cur = text.split(), [], ""
    if not cjk:
        for w in words:
            if len(cur) + 1 + len(w) > 36:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            lines.append(cur)
    else:
        for ch in text:
            if len(cur) >= width and ch not in "，。！？、；：）：":
                lines.append(cur)
                cur = ""
            cur += ch
        if cur:
            lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + ["".join(lines[max_lines - 1 :])]
    return "\n".join(lines[:max_lines])


def draw(path: Path, *, size: int, y: str, color: str = "white", box: bool = True) -> str:
    b = ":box=1:boxcolor=black@0.55:boxborderw=10" if box else ""
    return (f"drawtext=fontfile={FONT}:textfile='{path}':fontcolor={color}:"
            f"fontsize={size}:line_spacing=6{b}:x=(w-tw)/2:y={y}")


def visual_segment(
    src: Path,
    dst: Path,
    *,
    seconds: float,
    caption: Path,
    lower: Path,
    beat: int,
    vertical: bool,
) -> bool:
    if not src.exists():
        return False
    slow = seconds / max(0.1, dur(src))
    w, h = (1056, 1920) if vertical else (1280, 704)
    if beat % 4 == 0:
        zoom = "1.0+0.0008*on"
    elif beat % 4 == 1:
        zoom = "1.14-0.0012*on"
    elif beat % 4 == 2:
        zoom = "1.08"
    else:
        zoom = "1.10-0.0006*on"
    x = "iw/2-(iw/zoom/2)" if beat % 4 != 3 else "iw-iw/zoom-(iw/zoom/2)*0"
    y = "ih/2-(ih/zoom/2)"
    vf = (
        f"setpts={slow:.6f}*PTS,fps={FPS},scale={w}:{h}:flags=lanczos,"
        f"zoompan=z='{zoom}':x='{x}':y='{y}':d=1:s={w//2}x{h//2}:fps={FPS},"
        f"crop={w//2}:{h//2}:(iw-ow)/2:(ih-oh)/2,"
        "deshake=rx=16:ry=16:edge=mirror,"
        "eq=contrast=1.06:saturation=1.18:gamma=1.06,"
        "colorbalance=rs=0.02:gs=0.0:bs=-0.02,unsharp=5:5:0.4:5:5:0,"
        + draw(caption, size=27, y="h*0.76")
        + "," + draw(lower, size=20, y="h*0.10", color="0xE8C07A")
    )
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", vf, "-an",
             "-t", f"{seconds:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", str(FPS), str(dst)])
    return p.returncode == 0 and dst.exists()


def card(src: Path, dst: Path, *, seconds: float, title: str, sub: str, vertical: bool) -> bool:
    w, h = (704, 1280) if vertical else (1280, 704)
    td = dst.parent / "text"
    td.mkdir(parents=True, exist_ok=True)
    tf, sf = td / f"{dst.stem}_title.txt", td / f"{dst.stem}_sub.txt"
    tf.write_text(wrap(title, cjk=any(ord(c) > 127 for c in title), width=16), encoding="utf-8")
    sf.write_text(wrap(sub, cjk=any(ord(c) > 127 for c in sub), width=22), encoding="utf-8")
    vf = (
        f"scale={w}:{h},gblur=sigma=32,eq=brightness=-0.22:saturation=0.78,"
        + draw(tf, size=42 if vertical else 52, y="h*0.42")
        + ",drawbox=x=(w-84)/2:y=h*0.51:w=84:h=3:color=0xC8A45C@0.9:t=fill"
        + "," + draw(sf, size=22 if vertical else 26, y="h*0.56", color="0xC9D3DE", box=False)
    )
    p = run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", str(FPS),
             "-i", str(src), "-t", f"{seconds:.3f}", "-vf", vf, "-an",
             "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
             "-r", str(FPS), str(dst)])
    return p.returncode == 0 and dst.exists()


def xfade_concat(parts: List[Path], dst: Path) -> bool:
    if not parts:
        return False
    if len(parts) == 1:
        p = run(["ffmpeg", "-v", "error", "-y", "-i", str(parts[0]), "-c", "copy", str(dst)])
        return p.returncode == 0

    cmd = ["ffmpeg", "-v", "error", "-y"]
    for part in parts:
        cmd += ["-i", str(part)]
    durations = [dur(p) for p in parts]
    filters = []
    for i, d in enumerate(durations):
        filters.append(f"[{i}:v]scale=iw:ih,fps={FPS},trim=duration={max(0.2, d):.3f},setpts=PTS-STARTPTS[v{i}]")
    label = "v0"
    prev = durations[0]
    for i in range(1, len(parts)):
        offset = max(0.0, prev - TRANSITION)
        filters.append(f"[{label}][v{i}]xfade=transition=fade:duration={TRANSITION}:offset={offset:.3f}[x{i}]")
        label = f"x{i}"
        prev = prev + durations[i] - TRANSITION
    cmd += ["-filter_complex", ";".join(filters), "-map", f"[{label}]", "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-r", str(FPS), str(dst)]
    p = run(cmd)
    if p.returncode == 0:
        return True
    # Honest fallback: hard cuts still produce a real video.
    lst = dst.parent / "concat_fallback.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts), encoding="utf-8")
    p = run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(dst)])
    return p.returncode == 0


def make_music(path: Path, seconds: float) -> bool:
    sr = 44100
    n = int(sr * seconds)
    t = np.arange(n) / sr
    mix = np.zeros(n)
    beat = 60 / 76
    bar = beat * 4
    chords = [[220, 261.63, 329.63], [174.61, 220, 261.63],
              [261.63, 329.63, 392], [196, 246.94, 293.66]]
    for b in range(int(math.ceil(seconds / bar))):
        st, en = b * bar, min(seconds, (b + 1) * bar)
        i0, i1 = int(st * sr), int(en * sr)
        if i1 <= i0:
            continue
        tt = t[i0:i1] - st
        env = np.clip(np.minimum(tt / 0.8, (en - st - tt) / 1.0), 0, 1)
        for f in chords[b % 4]:
            mix[i0:i1] += 0.08 * env * np.sin(2 * np.pi * f * tt)
    rng = np.random.default_rng(9)
    for k in range(int(seconds / beat)):
        i, L = int((k * beat + beat / 2) * sr), int(0.03 * sr)
        if i + L < n:
            mix[i:i + L] += 0.012 * rng.standard_normal(L) * np.exp(-np.arange(L) / (0.01 * sr))
    mix /= max(1e-9, float(np.max(np.abs(mix)))) * 1.15
    stereo = np.stack([mix * 0.97, mix], axis=1)
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())
    return path.exists()


def pick_lines(rows: List[Dict[str, Any]], max_lines: int = MAX_LINES) -> List[Dict[str, Any]]:
    usable = [r for r in rows if isinstance(r, dict) and str(r.get("text") or "").strip()]
    picked: List[Dict[str, Any]] = []
    speakers: set[str] = set()
    for r in usable:
        who = str(r.get("speaker") or "")
        if who and who not in speakers:
            picked.append(r)
            speakers.add(who)
        if len(picked) >= max_lines:
            return picked
    for r in usable:
        if r not in picked:
            picked.append(r)
        if len(picked) >= max_lines:
            break
    return picked


def build_one(label: str, lang: str, work: Path, music: Path, kokoro: Any, yue: Any) -> Optional[Dict[str, Any]]:
    script = json.loads((work / "script.json").read_text(encoding="utf-8"))
    voice_cast = json.loads((work / "voice_cast.json").read_text(encoding="utf-8"))
    lines_all = json.loads((work / "dialogue_lines.json").read_text(encoding="utf-8"))
    lines = pick_lines(lines_all.get(lang, []))
    if not lines:
        return None

    shots = sorted((work / "shots").glob("*.mp4")) if (work / "shots").is_dir() else []
    base_clip = work / "clip_raw.mp4"
    if not shots and not base_clip.exists():
        return None
    visual_sources = shots or [base_clip]
    vertical = dims(visual_sources[0])[1] > dims(visual_sources[0])[0]

    d = work / "character_story" / lang
    d.mkdir(parents=True, exist_ok=True)
    text_dir = d / "text"
    text_dir.mkdir(parents=True, exist_ok=True)

    title = str(script.get("title") or "A City, A Story")
    sub = str(script.get("logline") or "Real people. Real places.")
    card_src = visual_sources[0]
    parts: List[Path] = []
    voices: List[Dict[str, Any]] = []
    timeline: List[Dict[str, Any]] = []

    title_part = d / "00_title.mp4"
    if not card(card_src, title_part, seconds=TITLE_SEC, title=title, sub=sub, vertical=vertical):
        return None
    parts.append(title_part)

    for i, line in enumerate(lines, 1):
        member = next(
            (c for c in voice_cast if str(c.get("name")) == str(line.get("speaker"))),
            next((c for c in voice_cast if c.get("id") == "narrator"), voice_cast[0] if voice_cast else {}),
        )
        raw = d / f"vo_{i:02d}_raw.wav"
        fit = d / f"vo_{i:02d}.wav"
        text = str(line.get("text") or "").strip()
        delivery = str(line.get("delivery") or "").strip() or default_delivery(
            member.get("age_years"), str(member.get("apparent_gender") or "unknown")
        )
        if not synthesize(
            text, member, lang, raw, fit, kokoro, yue,
            emotion=str(line.get("emotion") or ""), delivery=delivery,
        ):
            continue
        if not fit_voice(fit, fit, BEAT_SEC - 0.25):
            continue
        caption = text_dir / f"cap_{i:02d}.txt"
        caption.write_text(wrap(text, cjk=lang != "en"), encoding="utf-8")
        lower = text_dir / f"lower_{i:02d}.txt"
        lower.write_text(
            f"{member.get('name', 'Narrator')} · {member.get('role', '')}".strip(" ·"),
            encoding="utf-8",
        )
        src = visual_sources[(i - 1) % len(visual_sources)]
        part = d / f"{i:02d}_beat.mp4"
        if not visual_segment(src, part, seconds=BEAT_SEC, caption=caption, lower=lower,
                              beat=i, vertical=vertical):
            continue
        parts.append(part)
        start = TITLE_SEC + (i - 1) * (BEAT_SEC - TRANSITION) + 0.25
        voices.append({"wav": fit, "start": start})
        timeline.append({
            "speaker": line.get("speaker"),
            "voice_name": member.get("name"),
            "age_years": member.get("age_years"),
            "apparent_gender": member.get("apparent_gender"),
            "voice_style": member.get("voice_style"),
            "delivery": delivery,
            "sid": member.get("voice_sid"),
            "speed": member.get("voice_speed"),
            "pitch": member.get("yue_pitch", 1.0),
            "text": text,
            "at": round(start, 3),
        })

    if len(parts) < 2:
        return None
    end_part = d / "99_end.mp4"
    end_text = "Every story has a face." if lang == "en" else (
        "每张脸，都是一个故事。" if lang == "zh" else "每塊面，都有一個故事。"
    )
    if card(card_src, end_part, seconds=END_SEC, title=end_text,
            sub="AI-generated realistic characters · not a real person", vertical=vertical):
        parts.append(end_part)

    visual_only = d / "visual.mp4"
    if not xfade_concat(parts, visual_only):
        return None

    total = dur(visual_only)
    if total <= 0:
        return None
    mix = np.zeros(int(SR * total))
    for v in voices:
        with wave.open(str(v["wav"]), "rb") as fh:
            data = np.frombuffer(fh.readframes(fh.getnframes()), dtype="<i2").astype(np.float32) / 32768
        i0 = int(float(v["start"]) * SR)
        i1 = min(len(mix), i0 + len(data))
        if i1 > i0:
            mix[i0:i1] += data[: i1 - i0]
    with wave.open(str(music), "rb") as fh:
        bed = np.frombuffer(fh.readframes(min(fh.getnframes(), int(SR * total))), dtype="<i2").astype(np.float32) / 32768
    if bed.size >= len(mix):
        mix += bed[: len(mix)] * 0.22
    peak = float(np.max(np.abs(mix))) or 1.0
    if peak > 0.97:
        mix *= 0.97 / peak
    final_audio = d / "mix.wav"
    stereo = np.stack([mix, mix], axis=1)
    with wave.open(str(final_audio), "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes((np.clip(stereo, -1, 1) * 32767).astype("<i2").tobytes())

    final = work / f"character_story_{lang}.mp4"
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(visual_only), "-i", str(final_audio),
             "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest",
             "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-movflags", "+faststart", str(final)])
    if p.returncode != 0 or not final.exists():
        return None
    return {
        "language": lang,
        "output": str(final),
        "duration_s": round(dur(final), 2),
        "shots": len(parts),
        "voices": timeline,
        "transition_s": TRANSITION,
        "deshake": True,
        "synthetic_voice": True,
        "lip_sync": False,
        "cloud_used": False,
    }


def main() -> int:
    music = OUT / "character_story_music.wav"
    if not music.exists():
        make_music(music, 30.0)

    labels = sorted({p.name for p in OUT.glob("photo_*") if p.is_dir()})
    if not labels:
        raise SystemExit(f"no photo_* work dirs under {OUT}")
    kokoro: Dict[str, Any] = {}
    yue: Any = None
    results: Dict[str, Any] = {}
    for label in labels:
        work = OUT / label
        need = ["script.json", "voice_cast.json", "dialogue_lines.json"]
        if any(not (work / f).exists() for f in need):
            results[label] = {"ok": False, "reason": "missing script/voice_cast/dialogue_lines"}
            continue
        results[label] = {}
        for lang in ("zh", "en", "yue"):
            if lang == "yue":
                if yue is None:
                    try:
                        yue = build_yue()
                    except Exception as exc:
                        yue = False
                        print(f"[yue] VITS unavailable: {exc}", flush=True)
                engine = yue
            else:
                if lang not in kokoro:
                    try:
                        kokoro[lang] = build_kokoro(lang)
                    except Exception as exc:
                        kokoro[lang] = False
                        print(f"[{lang}] Kokoro unavailable: {exc}", flush=True)
                engine = kokoro[lang]
            if not engine:
                results[label][lang] = {"ok": False, "reason": "local TTS model unavailable"}
                continue
            item = build_one(label, lang, work, music,
                             engine if lang != "yue" else None,
                             engine if lang == "yue" else None)
            results[label][lang] = item or {"ok": False, "reason": "missing clip or TTS/ffmpeg failure"}
            print(f"[{label}][{lang}] {results[label][lang].get('output') or results[label][lang].get('reason')}", flush=True)

    summary = {
        "series": "character-story shorts",
        "format": f"{FPS}fps, {BEAT_SEC}s beats, {TRANSITION}s crossfade, deshake on",
        "languages": ["zh", "en", "yue"],
        "cloud_used": False,
        "lip_sync": False,
        "synthetic_voice": True,
        "synthetic_cast": True,
        "real_faces_used": False,
        "results": results,
    }
    (OUT / "character_story_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("format", "cloud_used", "lip_sync")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
