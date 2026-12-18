"""45-second director's cut, 3 languages, from the photo stories.

Vertical 704x1280, 24 fps. Structure: 3.2s hook card + 7 x 5.0s story beats
+ 6.8s end card = 45.0s. Visuals reuse the un-watermarked Wan2.2 clips, slowed
to 5s, warm grade + grain + vignette; local TTS narration; original local music.

No cloud, no lip-sync, synthetic voices.
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/video_tasks"
DST = ROOT / "output/director_45s"
PIPER = ROOT / ".venv/bin/piper"
EN_VOICE = ROOT / "backends/piper-voices/en_US-ryan-high.onnx"
ZH_VOICE = ROOT / "backends/piper-voices/zh_CN-huayan-medium.onnx"
YUE_DIR = ROOT / "backends/sherpa-tts/vits-cantonese-hf-xiaomaiiwn"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

HOOK_SEC, SCENE_SEC, END_SEC = 3.2, 5.0, 6.8
SLOW = SCENE_SEC / 3.375
PITCH = {"en": 1.0, "zh": 0.94, "yue": 0.94}
SCENES = [f"photo_{i:02d}" for i in range(1, 8)]

TITLE = {
    "en": {"title": "ONE CITY. ONE MORNING.", "sub": "Every face holds a story.",
           "end": "EVERY STORY HAS A FACE.", "cta": "Follow for Part 2"},
    "zh": {"title": "一座城，一个早晨", "sub": "每张脸，都藏着一个故事",
           "end": "每个故事，都有一张脸", "cta": "关注，看下一集"},
    "yue": {"title": "一座城，一個早晨", "sub": "每一塊面，都收埋一個故事",
            "end": "每個故事，都有一塊面", "cta": "關注，睇下一集"},
}

CONTENT = {
    "en": {
        "hook": "One city. One morning. Every face holds a story.",
        "scenes": [
            "Six a.m. The city reads its own news.",
            "She types the first line before the sun is up.",
            "By seven, the market already knows who is gone.",
            "An ordinary man carries more than a bag.",
            "At the park, the tape tells a different story.",
            "At home, a family pretends not to worry.",
            "By midnight, one editor decides what the city believes.",
        ],
        "end": "Every story has a face. Follow for part two.",
    },
    "zh": {
        "hook": "一座城，一个早晨。每张脸，都藏着一个故事。",
        "scenes": [
            "清晨六点，城市读着自己的新闻。",
            "太阳还没升起，她写下第一行。",
            "七点，菜市场已经知道谁不见了。",
            "一个普通人，提着的不只是一个袋子。",
            "公园里，警戒线说着另一个版本。",
            "回到家，一家人假装什么都不担心。",
            "午夜，一个编辑决定这座城市相信什么。",
        ],
        "end": "每个故事，都有一张脸。关注，看下一集。",
    },
    "yue": {
        "hook": "一座城，一個早晨。每一塊面，都收埋一個故事。",
        "scenes": [
            "清晨六點，城市睇住自己嘅報紙。",
            "太陽未出，佢寫低第一行。",
            "街市已經知道邊個走咗。",
            "佢拎住嘅唔止一個袋。",
            "封鎖線講緊另一個版本。",
            "一家人扮住唔擔心。",
            "一個編輯，決定我哋相信咩。",
        ],
        "end": "每個故事，都有一塊面。關注，睇下一集。",
    },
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
    if lang in ("en", "zh"):
        model = EN_VOICE if lang == "en" else ZH_VOICE
        p = subprocess.run([str(PIPER), "-m", str(model), "-f", str(wav)],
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


def fit(src: Path, dst: Path, target: float, pitch: float) -> bool:
    d = dur(src)
    if d <= 0:
        return False
    parts = []
    if abs(pitch - 1.0) > 0.02:
        parts.append(f"asetrate=22050*{pitch},aresample=22050,atempo={1/pitch:.5f}")
    if d > target:
        parts.append(f"atempo={min(1.45, d / target):.5f}")
    parts += ["apad", "loudnorm=I=-16:TP=-2:LRA=11",
              "afade=t=in:st=0:d=0.04",
              "afade=t=out:st=%0.3f:d=0.10" % max(0.1, target - 0.10)]
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", ",".join(parts),
             "-ar", "44100", "-ac", "1", "-t", f"{target:.3f}", str(dst)])
    return p.returncode == 0 and dst.exists()


def wrap_en(text: str, width: int = 36) -> str:
    if len(text) <= width:
        return text
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "\n".join(lines)


def draw_line(tag: str, fs: int, y: str, color: str = "white") -> str:
    return (f"drawtext=fontfile={FONT}:textfile='{tag}':fontcolor={color}:"
            f"fontsize={fs}:line_spacing=8:box=1:boxcolor=black@0.5:boxborderw=12:"
            f"x=(w-tw)/2:y={y}")


def scene(label: str, lang: str, text: str, vo: Path, dst: Path, caption: Path) -> bool:
    caption.write_text(wrap_en(text) if lang == "en" else text, encoding="utf-8")
    vivid = ("eq=contrast=1.07:saturation=1.32:gamma=1.10:brightness=0.015,"
             "colorbalance=rs=0.03:gs=0.005:bs=-0.03,"
             "unsharp=5:5:0.5:5:5:0")
    vf = (f"setpts={SLOW:.6f}*PTS,fps=24," + vivid + "," +
          draw_line(str(caption), 27, "h*0.76"))
    p = run(["ffmpeg", "-v", "error", "-y",
             "-i", str(OUT / label / "clip_raw.mp4"), "-i", str(vo),
             "-vf", vf, "-map", "0:v", "-map", "1:a",
             "-af", "apad", "-t", f"{SCENE_SEC:.3f}",
             "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", "24",
             "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1", str(dst)])
    return p.returncode == 0 and dst.exists() and abs(dur(dst) - SCENE_SEC) < 0.2


def card(lang: str, kind: str, vo: Path, dst: Path, subdir: Path) -> bool:
    t = TITLE[lang]
    if kind == "hook":
        title, sub, cta, secs = t["title"], t["sub"], "", HOOK_SEC
        fs, y1, y2 = 46, "h*0.40", "h*0.50"
    else:
        title, sub, cta, secs = t["end"], "", t["cta"], END_SEC
        fs, y1, y2 = 42, "h*0.38", "h*0.47"

    tf, sf, cf = subdir / f"{kind}_title.txt", subdir / f"{kind}_sub.txt", subdir / f"{kind}_cta.txt"
    tf.write_text(title, encoding="utf-8")
    sf.write_text(sub, encoding="utf-8")
    cf.write_text(cta, encoding="utf-8")

    filters = [draw_line(str(tf), fs, y1),
               "drawbox=x=(w-90)/2:y=h*0.455:w=90:h=3:color=0xC8A45C@0.9:t=fill"]
    if sub:
        filters.append(draw_line(str(sf), 23, y2, "0xC9D3DE"))
    if cta:
        filters.append(draw_line(str(cf), 26, "h*0.56", "0xE8C98A"))

    p = run(["ffmpeg", "-v", "error", "-y",
             "-f", "lavfi", "-i", f"color=c=0x0B0F14:s=704x1280:r=24:d={secs}",
             "-i", str(vo), "-vf", ",".join(filters),
             "-map", "0:v", "-map", "1:a", "-af", "apad", "-t", str(secs),
             "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", "24",
             "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1", str(dst)])
    return p.returncode == 0 and dst.exists()


def make_music(path: Path, seconds: float = 45.0) -> bool:
    sr = 44100
    n = int(sr * seconds)
    t = np.arange(n) / sr
    mix = np.zeros(n)
    bpm = 90.0
    beat = 60.0 / bpm
    bar = 4 * beat
    chords = [[220.00, 261.63, 329.63],
              [174.61, 220.00, 261.63],
              [261.63, 329.63, 392.00],
              [196.00, 246.94, 293.66]]
    for b in range(int(math.ceil(seconds / bar))):
        st, en = b * bar, min(seconds, (b + 1) * bar)
        i0, i1 = int(st * sr), int(en * sr)
        if i1 <= i0:
            continue
        tt = t[i0:i1] - st
        env = np.clip(np.minimum(tt / 0.8, (en - st - tt) / 1.0), 0, 1)
        for f in chords[b % 4]:
            for det in (-0.0025, 0.0, 0.0025):
                mix[i0:i1] += 0.10 * env * np.sin(2 * np.pi * f * (1 + det) * tt + b * 0.7)
        mix[i0:i1] += 0.16 * env * np.sin(2 * np.pi * (chords[b % 4][0] / 2) * tt)
        for k in range(4):
            ks = st + k * beat
            ki, kl = int(ks * sr), int(0.22 * sr)
            if ki + kl > n:
                kl = n - ki
            kt = np.arange(kl) / sr
            mix[ki:ki + kl] += 0.30 * np.exp(-kt / 0.06) * np.sin(2 * np.pi * 55 * kt)
    rng = np.random.default_rng(7)
    for k in range(int(seconds / beat)):
        i, L = int((k * beat + beat / 2) * sr), int(0.03 * sr)
        if i + L < n:
            mix[i:i + L] += 0.015 * rng.standard_normal(L) * np.exp(-np.arange(L) / (0.01 * sr))
    mix /= max(1e-9, np.max(np.abs(mix))) * 1.15
    data = np.stack([mix * 0.97, mix], axis=1)
    pcm = (np.clip(data, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path.exists()


def build(lang: str, manifest: dict) -> Path | None:
    d = DST / lang
    d.mkdir(parents=True, exist_ok=True)
    subs = d / "text"
    subs.mkdir(exist_ok=True)

    segs = []
    # hook
    raw = d / "vo_hook.wav"
    if not tts(CONTENT[lang]["hook"], lang, raw):
        return None
    fitv = d / "vo_hook_fit.wav"
    if not fit(raw, fitv, 2.9, PITCH[lang]):
        return None
    hook = d / "00_hook.mp4"
    if not card(lang, "hook", fitv, hook, subs):
        return None
    segs.append(hook)

    for i, label in enumerate(SCENES):
        text = CONTENT[lang]["scenes"][i]
        raw = d / f"vo_{i+1:02d}.wav"
        if not tts(text, lang, raw):
            return None
        fitv = d / f"vo_{i+1:02d}_fit.wav"
        if not fit(raw, fitv, 4.6, PITCH[lang]):
            return None
        seg = d / f"{i+1:02d}_{label}.mp4"
        cap = subs / f"{i+1:02d}_{label}.txt"
        if not scene(label, lang, text, fitv, seg, cap):
            return None
        segs.append(seg)

    raw = d / "vo_end.wav"
    if not tts(CONTENT[lang]["end"], lang, raw):
        return None
    fitv = d / "vo_end_fit.wav"
    if not fit(raw, fitv, 4.2, PITCH[lang]):
        return None
    end = d / "99_end.mp4"
    if not card(lang, "end", fitv, end, subs):
        return None
    segs.append(end)

    lst = d / "concat.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs))
    base = d / "base.mp4"
    p = run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(lst), "-c", "copy", str(base)])
    if p.returncode != 0:
        return None

    music = DST / "music_bed.wav"
    if not music.exists():
        make_music(music, 45.0)

    final = DST / f"FILM_45s_{lang}.mp4"
    vf = ("vignette=PI/7,noise=alls=3:allf=t+u,"
          "fade=t=in:st=0:d=0.5,fade=t=out:st=44.3:d=0.7,format=yuv420p")
    af = ("[1:a]volume=0.16,afade=t=in:st=0:d=1.2,"
          "afade=t=out:st=43.0:d=2.0[mus];"
          "[0:a][mus]amix=inputs=2:duration=first:normalize=0[a]")
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(base), "-i", str(music),
             "-filter_complex", f"[0:v]{vf}[v];{af}",
             "-map", "[v]", "-map", "[a]", "-t", "45",
             "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", "24",
             "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "1", str(final)])
    if p.returncode != 0 or not final.exists():
        return None
    manifest["output"] = str(final)
    manifest["duration"] = round(dur(final), 2)
    return final


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    allm = {
        "film": "One City, One Morning",
        "format": "704x1280 vertical, 24fps, 45s",
        "timeline": {"hook": HOOK_SEC, "scenes": 7 * SCENE_SEC, "end": END_SEC},
        "cloud_used": False, "lip_sync": False, "synthetic_voice": True,
        "visuals": "Wan2.2-TI2V-5B local clips, slowed to 5s, warm grade + grain",
        "music": "original 90 BPM ambient bed, generated locally with numpy",
        "languages": {},
    }
    ok = True
    for lang in ("en", "zh", "yue"):
        m = {"voice": {"en": "piper ryan-high", "zh": "piper huayan-medium",
                       "yue": "sherpa-onnx cantonese"}[lang],
             "pitch": PITCH[lang]}
        f = build(lang, m)
        m["ok"] = f is not None
        ok = ok and m["ok"]
        allm["languages"][lang] = m
        print(lang, "->", m.get("output"), m.get("duration"), flush=True)

    allm["ok"] = ok
    (DST / "manifest.json").write_text(
        json.dumps(allm, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
