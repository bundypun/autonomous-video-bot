"""Build a short 3-language STORY film from the photo stories (for review).

Structure: title card -> 4 scenes -> end card.
Visuals reuse the already-rendered, watermarked photo clips (no new GPU work).
Narration is local offline TTS (Piper EN/ZH, sherpa-onnx Cantonese), one
storyteller voice per language. No lip-sync, no cloud, synthetic voice.

Output: output/story_check/story_{en,zh,yue}.mp4 + manifest.json
"""
from __future__ import annotations

import json
import struct
import subprocess
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/video_tasks"
DST = ROOT / "output/story_check"
PIPER = ROOT / ".venv/bin/piper"
EN_VOICE = ROOT / "backends/piper-voices/en_US-ryan-high.onnx"
ZH_VOICE = ROOT / "backends/piper-voices/zh_CN-huayan-medium.onnx"
YUE_DIR = ROOT / "backends/sherpa-tts/vits-cantonese-hf-xiaomaiiwn"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

CLIP_SEC = 3.375
TARGET_SEC = 3.30
PITCH = {"en": 1.0, "zh": 0.95, "yue": 0.95}

SCENES = ["photo_01", "photo_02", "photo_03", "photo_04"]

LINES = {
    "en": [
        "Every city wakes with a story.",
        "A young reporter chases it, one post at a time.",
        "The market knows this face.",
        "And an ordinary man carries the day home.",
    ],
    "zh": [
        "城市每天醒来，都带着一个故事。",
        "年轻的记者，一条一条地追寻。",
        "菜市场都认得这张脸。",
        "普通人把日子，慢慢扛回家。",
    ],
    "yue": [
        "城市每日早上，都有一個故事。",
        "後生記者每日追尋真相。",
        "街市個個都識呢個人。",
        "普通人將日子慢慢拎返屋企。",
    ],
}

TITLE = {
    "en": ("ONE CITY, ONE MORNING", "a story from the photos"),
    "zh": ("一座城，一个早晨", "一个来自照片的故事"),
    "yue": ("一座城，一個早晨", "一個來自照片嘅故事"),
}
END = {
    "en": ("Thanks for watching", "synthetic voice · no lip-sync"),
    "zh": ("谢谢观看", "合成语音 · 无对口型"),
    "yue": ("多謝觀看", "合成聲音 · 無對口型"),
}


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def dur(p: Path) -> float:
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(p)])
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def tts(text: str, lang: str, wav: Path) -> bool:
    if lang == "en":
        p = subprocess.run([str(PIPER), "-m", str(EN_VOICE), "-f", str(wav)],
                           input=text.encode(), capture_output=True)
        return p.returncode == 0 and dur(wav) > 0.3
    if lang == "zh":
        p = subprocess.run([str(PIPER), "-m", str(ZH_VOICE), "-f", str(wav)],
                           input=text.encode(), capture_output=True)
        return p.returncode == 0 and dur(wav) > 0.3

    import sherpa_onnx
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(YUE_DIR / "vits-cantonese-hf-xiaomaiiwn.onnx"),
                lexicon=str(YUE_DIR / "lexicon.txt"),
                tokens=str(YUE_DIR / "tokens.txt")),
            num_threads=2, provider="cpu"),
        rule_fsts=str(YUE_DIR / "rule.fst"), max_num_sentences=1)
    a = sherpa_onnx.OfflineTts(cfg).generate(text, sid=0, speed=1.0)
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(a.sample_rate)
        w.writeframes(struct.pack("<%dh" % len(a.samples),
                     *[int(max(-1, min(1, s)) * 32767) for s in a.samples]))
    return dur(wav) > 0.3


def fit(src: Path, dst: Path, pitch: float) -> bool:
    d = dur(src)
    if d <= 0:
        return False
    parts = []
    if abs(pitch - 1.0) > 0.02:
        parts.append(f"asetrate=22050*{pitch},aresample=22050,atempo={1/pitch:.5f}")
    if d > TARGET_SEC:
        parts.append(f"atempo={min(1.45, d / TARGET_SEC):.5f}")
    parts += ["apad", "loudnorm=I=-16:TP=-2:LRA=11",
              "afade=t=in:st=0:d=0.05",
              "afade=t=out:st=%0.3f:d=0.12" % (TARGET_SEC - 0.12)]
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", ",".join(parts),
             "-ar", "44100", "-ac", "1", "-t", f"{TARGET_SEC:.3f}", str(dst)])
    return p.returncode == 0 and dst.exists()


def scene(label: str, lang: str, sub: str, wav: Path, dst: Path) -> bool:
    subfile = DST / "subs" / f"{label}_{lang}.txt"
    subfile.write_text(sub, encoding="utf-8")
    vivid = "eq=contrast=1.08:saturation=1.28:gamma=1.02,unsharp=5:5:0.5:5:5:0.0"
    draw = (
        f"drawtext=fontfile={FONT}:textfile='{subfile}':fontcolor=white:fontsize=28:"
        "line_spacing=8:box=1:boxcolor=black@0.55:boxborderw=12:"
        "x=(w-tw)/2:y=h*0.78"
    )
    vf = vivid + "," + draw
    p = run(["ffmpeg", "-v", "error", "-y",
             "-i", str(OUT / label / "clip_raw.mp4"), "-i", str(wav),
             "-vf", vf, "-map", "0:v", "-map", "1:a",
             "-filter:a", "apad", "-t", f"{CLIP_SEC:.3f}",
             "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", "24",
             "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1", str(dst)])
    return p.returncode == 0 and dst.exists() and abs(dur(dst) - CLIP_SEC) < 0.15


def card(lang: str, kind: str, dst: Path, seconds: float) -> bool:
    title, sub = TITLE[lang] if kind == "title" else END[lang]
    tf = DST / "subs" / f"{kind}_{lang}_title.txt"
    sf = DST / "subs" / f"{kind}_{lang}_sub.txt"
    tf.write_text(title, encoding="utf-8")
    sf.write_text(sub, encoding="utf-8")
    fs = 46 if kind == "title" else 40
    draw = (
        f"drawtext=fontfile={FONT}:textfile='{tf}':fontcolor=white:fontsize={fs}:"
        "x=(w-tw)/2:y=h*0.42,"
        f"drawtext=fontfile={FONT}:textfile='{sf}':fontcolor=0xB9C4D0:fontsize=24:"
        "x=(w-tw)/2:y=h*0.52"
    )
    p = run(["ffmpeg", "-v", "error", "-y",
             "-f", "lavfi", "-i", f"color=c=0x0E1318:s=704x1280:r=24:d={seconds}",
             "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
             "-vf", draw, "-t", str(seconds),
             "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", "24",
             "-c:a", "aac", "-b:a", "96k", "-ar", "44100", "-ac", "1", str(dst)])
    return p.returncode == 0 and dst.exists()


def build(lang: str, manifest: dict) -> Path | None:
    segs = []
    t = DST / lang / "00_title.mp4"
    if not card(lang, "title", t, 2.2):
        return None
    segs.append(t)

    for i, label in enumerate(SCENES):
        raw = DST / lang / f"vo_{i+1:02d}.wav"
        if not tts(LINES[lang][i], lang, raw):
            return None
        f = DST / lang / f"vo_{i+1:02d}_fit.wav"
        if not fit(raw, f, PITCH[lang]):
            return None
        seg = DST / lang / f"{i+1:02d}_{label}.mp4"
        if not scene(label, lang, LINES[lang][i], f, seg):
            return None
        segs.append(seg)
        manifest["scenes"].append({"photo": label, "line": LINES[lang][i]})

    e = DST / lang / "99_end.mp4"
    if not card(lang, "end", e, 2.4):
        return None
    segs.append(e)

    lst = DST / lang / "concat.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs))
    final = DST / f"story_{lang}.mp4"
    p = run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(lst), "-c", "copy", str(final)])
    manifest["output"] = str(final) if p.returncode == 0 else None
    manifest["duration_seconds"] = round(dur(final), 2) if p.returncode == 0 else None
    return final if p.returncode == 0 else None


def main() -> int:
    (DST / "subs").mkdir(parents=True, exist_ok=True)
    allm = {"story": "One city, one morning", "scenes": [], "languages": {},
            "cloud_used": False, "lip_sync": False, "synthetic_voice": True}
    ok = True
    for lang in ("en", "zh", "yue"):
        (DST / lang).mkdir(parents=True, exist_ok=True)
        m = {"scenes": []}
        f = build(lang, m)
        m["voice"] = {"en": "piper en_US-ryan-high",
                      "zh": "piper zh_CN-huayan-medium",
                      "yue": "sherpa-onnx vits-cantonese"}[lang]
        m["pitch_factor"] = PITCH[lang]
        ok = ok and f is not None
        allm["languages"][lang] = m
        print(lang, "->", m.get("output"), m.get("duration_seconds"))
    allm["ok"] = ok
    (DST / "manifest.json").write_text(
        json.dumps(allm, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
