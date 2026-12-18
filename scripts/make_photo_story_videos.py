"""Per-photo story videos: 7 photos x 3 languages.

Each photo becomes a 15.5 s vertical short built from that photo's own story:
  2.2 s title card (blurred frame from the synthetic clip)
+ 5.0 s beat 1 (slow push-in, caption + narration)
+ 5.0 s beat 2 (slow pull-back, caption + narration)
+ 3.3 s end card (closing line)
= 15.5 s

All visuals are the existing un-watermarked Wan2.2 synthetic clips (no new GPU
work, no source-photo faces animated). Narration is local offline TTS. No cloud,
no lip-sync, synthetic voice. Also builds one combined film per language.
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/video_tasks"
DST = OUT
PIPER = ROOT / ".venv/bin/piper"
EN_VOICE = ROOT / "backends/piper-voices/en_US-ryan-high.onnx"
ZH_VOICE = ROOT / "backends/piper-voices/zh_CN-huayan-medium.onnx"
YUE_DIR = ROOT / "backends/sherpa-tts/vits-cantonese-hf-xiaomaiiwn"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

CLIP_SEC = 3.375
TITLE_SEC, BEAT_SEC, END_SEC = 2.2, 5.0, 3.3
TOTAL_SEC = TITLE_SEC + 2 * BEAT_SEC + END_SEC  # 15.5
SLOW = BEAT_SEC / CLIP_SEC
PITCH = {"en": 1.0, "zh": 0.94, "yue": 0.94}
LANGS = ("en", "zh", "yue")

BRAND = {"en": "ONE CITY, ONE MORNING",
         "zh": "一座城，一个早晨",
         "yue": "一座城，一個早晨"}

CLOSING = {"en": "Every story has a face.",
           "zh": "每个故事，都有一张脸。",
           "yue": "每個故事，都有一塊面。"}

# Per photo: title / subtitle / two narration beats.
STORY = {
    "photo_01": {
        "en": ("THE MORNING PAPER", "story 1 · one front page",
               "Every morning, the city reads itself in black and white.",
               "A bus route, a cleaner park — and a whole day begins."),
        "zh": ("晨报", "第 1 个故事 · 一个头版",
               "每天清晨，城市在报纸上读到自己。",
               "一条公交线，一个干净的公园，一天就这样开始。"),
        "yue": ("晨報", "第 1 個故事 · 一個頭版",
                "每日朝早，城市喺報紙度睇到自己。",
                "巴士照樣行，公園清潔，一日就咁開始。"),
    },
    "photo_02": {
        "en": ("POSTED AT DAWN", "story 2 · the first update",
               "Before sunrise, a young reporter posts the first update.",
               "By breakfast, the whole city is reading her screen."),
        "zh": ("黎明发布", "第 2 个故事 · 第一条消息",
               "太阳还没升起，年轻记者发出第一条消息。",
               "等到吃早餐时，整座城市都在看她的屏幕。"),
        "yue": ("黎明發佈", "第 2 個故事 · 第一個消息",
                "太陽未出，後生記者就發咗第一個消息。",
                "到食早餐嗰陣，全城都喺度睇佢個螢幕。"),
    },
    "photo_03": {
        "en": ("THE LOCAL HERO", "story 3 · the market knows her",
               "In the market, everyone knows the woman in the blue vest.",
               "She listens first, then fixes what she can."),
        "zh": ("街坊英雄", "第 3 个故事 · 菜市场认得她",
               "菜市场里，人人都认识穿蓝马甲的她。",
               "她先听完，再把手边的事一件件办好。"),
        "yue": ("街坊英雄", "第 3 個故事 · 街市識佢",
                "街市入面，個個都識著藍色背心嘅佢。",
                "佢先聽完，再逐件逐件做好。"),
    },
    "photo_04": {
        "en": ("THE LONG WALK HOME", "story 4 · one man, one bag",
               "One man, one bag, the same street every evening.",
               "What he carries home is heavier than it looks."),
        "zh": ("回家的路", "第 4 个故事 · 一个人，一个袋子",
               "一个人，一个袋子，每天傍晚走过同一条街。",
               "他提回家的，比看上去要重。"),
        "yue": ("返屋企嘅路", "第 4 個故事 · 一個人，一個袋",
                "一個人，一個袋，每日黃昏行同一段街。",
                "佢拎返屋企嘅，比睇落去更重。"),
    },
    "photo_05": {
        "en": ("THE PARK INCIDENT", "story 5 · questions at breakfast",
               "One headline stops the city at the breakfast table.",
               "In the park, the questions are still waiting."),
        "zh": ("公园事件", "第 5 个故事 · 早餐桌上的头条",
               "一条头条，让整座城市在早餐桌前停下。",
               "公园里，那些问题还在等一个答案。"),
        "yue": ("公園事件", "第 5 個故事 · 早餐枱前嘅標題",
                "一個標題，令全城喺早餐枱前停低。",
                "公園入面，啲問題仲等緊一個答案。"),
    },
    "photo_06": {
        "en": ("DINNER AT SIX", "story 6 · the whole world in one room",
               "At six, the whole world fits into one small room.",
               "A story, a meal, and someone knitting by the window."),
        "zh": ("六点的家", "第 6 个故事 · 一间小屋，整个世界",
               "六点钟，整个世界都装进一间小屋。",
               "一个故事，一顿饭，窗边还有人织着毛衣。"),
        "yue": ("六點嘅家", "第 6 個故事 · 成個世界喺一間屋",
                "六點鐘，成個世界都裝晒入一間屋仔。",
                "一個故事，一餐飯，窗邊仲有人織緊毛衣。"),
    },
    "photo_07": {
        "en": ("THE LAST DEADLINE", "story 7 · tomorrow's front page",
               "At midnight, one editor is still at the desk.",
               "Tomorrow's front page is being decided right now."),
        "zh": ("最后的截稿", "第 7 个故事 · 明天的头版",
               "午夜十二点，还有一个编辑坐在桌前。",
               "明天的头版，此刻正在被决定。"),
        "yue": ("最後截稿", "第 7 個故事 · 聽日嘅頭版",
                "午夜十二點，仲有一個編輯坐喺枱前。",
                "聽日嘅頭版，呢一刻正在決定。"),
    },
}

# Per-photo grade lean, so the seven shorts are not all identical.
GRADE = {
    "photo_01": "eq=contrast=1.06:saturation=1.26:gamma=1.10:brightness=0.012",
    "photo_02": "eq=contrast=1.08:saturation=1.30:gamma=1.08:brightness=0.010",
    "photo_03": "eq=contrast=1.05:saturation=1.34:gamma=1.11:brightness=0.014",
    "photo_04": "eq=contrast=1.09:saturation=1.22:gamma=1.07:brightness=0.008",
    "photo_05": "eq=contrast=1.10:saturation=1.18:gamma=1.06:brightness=0.006",
    "photo_06": "eq=contrast=1.04:saturation=1.32:gamma=1.12:brightness=0.016",
    "photo_07": "eq=contrast=1.05:saturation=1.35:gamma=1.30:brightness=0.010",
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


def wrap_en(text: str, width: int = 34) -> str:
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


def wrap_cjk(text: str, width: int = 15) -> str:
    if len(text) <= width:
        return text
    lines, cur = [], ""
    for ch in text:
        if len(cur) >= width and ch not in "，。！？、；：":
            lines.append(cur)
            cur = ""
        cur += ch
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def draw(tag: Path, fs: int, y: str, color: str = "white",
         box: bool = True) -> str:
    b = ":box=1:boxcolor=black@0.5:boxborderw=12" if box else ""
    return (f"drawtext=fontfile={FONT}:textfile='{tag}':fontcolor={color}:"
            f"fontsize={fs}:line_spacing=8{b}:x=(w-tw)/2:y={y}")


def frame(clip: Path, t: float, out: Path) -> bool:
    p = run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(clip),
             "-frames:v", "1", str(out)])
    return p.returncode == 0 and out.exists()


def card(photo: str, lang: str, kind: str, bg: Path, textdir: Path,
         vo: Path | None, dst: Path, index: int) -> bool:
    if kind == "title":
        title, sub = STORY[photo][lang][0], STORY[photo][lang][1]
        tf, sf = textdir / "title.txt", textdir / "sub.txt"
        tf.write_text(title, encoding="utf-8")
        sf.write_text(sub, encoding="utf-8")
        nf = textdir / "num.txt"
        nf.write_text(f"{index} / 7", encoding="utf-8")
        filters = [
            draw(tf, 44, "h*0.40"),
            "drawbox=x=(w-84)/2:y=h*0.485:w=84:h=3:color=0xC8A45C@0.9:t=fill",
            draw(sf, 23, "h*0.52", "0xC9D3DE"),
            "drawtext=fontfile=%s:textfile='%s':fontcolor=white@0.55:fontsize=18:"
            "x=36:y=44" % (FONT, nf),
        ]
        secs = TITLE_SEC
        brightness = -0.30
    else:
        cf = textdir / "closing.txt"
        bf = textdir / "brand.txt"
        cf.write_text(CLOSING[lang], encoding="utf-8")
        bf.write_text(BRAND[lang], encoding="utf-8")
        filters = [
            draw(cf, 38, "h*0.42"),
            "drawbox=x=(w-84)/2:y=h*0.495:w=84:h=3:color=0xC8A45C@0.9:t=fill",
            draw(bf, 20, "h*0.54", "0xC9D3DE", box=False),
        ]
        secs = END_SEC
        brightness = -0.38

    vf = (f"scale=704:1280,boxblur=22:2,eq=brightness={brightness}:saturation=0.8,"
          + ",".join(filters))
    cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "24",
           "-t", f"{secs:.3f}", "-i", str(bg)]
    if vo:
        cmd += ["-i", str(vo)]
        amap = ["-map", "0:v", "-map", "1:a", "-af", "apad"]
    else:
        cmd += ["-f", "lavfi", "-t", f"{secs:.3f}", "-i", "anullsrc=r=44100:cl=mono"]
        amap = ["-map", "0:v", "-map", "1:a"]
    cmd += ["-vf", vf, *amap, "-t", f"{secs:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-r", "24",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1", str(dst)]
    p = run(cmd)
    return p.returncode == 0 and dst.exists()


def beat(photo: str, lang: str, text: str, vo: Path, dst: Path,
         cap: Path, direction: str) -> bool:
    cap.write_text(wrap_en(text) if lang == "en" else wrap_cjk(text),
                   encoding="utf-8")
    if direction == "in":
        z = "1.0+0.0008*on"
    else:
        z = "1.16-0.0013*on"
    vf = (f"setpts={SLOW:.6f}*PTS,fps=24,scale=1056:1920:flags=lanczos,"
          f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
          "d=1:s=704x1280:fps=24,"
          f"{GRADE[photo]},colorbalance=rs=0.03:gs=0.005:bs=-0.03,"
          "unsharp=5:5:0.5:5:5:0,"
          + draw(cap, 26, "h*0.78"))
    p = run(["ffmpeg", "-v", "error", "-y",
             "-i", str(OUT / photo / "clip_raw.mp4"), "-i", str(vo),
             "-vf", vf, "-map", "0:v", "-map", "1:a", "-af", "apad",
             "-t", f"{BEAT_SEC:.3f}",
             "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", "24",
             "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1", str(dst)])
    return p.returncode == 0 and dst.exists() and abs(dur(dst) - BEAT_SEC) < 0.2


def make_music(path: Path, seconds: float) -> bool:
    sr = 44100
    n = int(sr * seconds)
    t = np.arange(n) / sr
    mix = np.zeros(n)
    beat = 60.0 / 90.0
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
                mix[i0:i1] += 0.10 * env * np.sin(
                    2 * np.pi * f * (1 + det) * tt + b * 0.7)
        mix[i0:i1] += 0.16 * env * np.sin(2 * np.pi * (chords[b % 4][0] / 2) * tt)
        for k in range(4):
            ks = st + k * beat
            ki, kl = int(ks * sr), int(0.22 * sr)
            if ki + kl > n:
                kl = n - ki
            kt = np.arange(kl) / sr
            mix[ki:ki + kl] += 0.30 * np.exp(-kt / 0.06) * np.sin(2 * np.pi * 55 * kt)
    rng = np.random.default_rng(11)
    for k in range(int(seconds / beat)):
        i, L = int((k * beat + beat / 2) * sr), int(0.03 * sr)
        if i + L < n:
            mix[i:i + L] += 0.015 * rng.standard_normal(L) * np.exp(-np.arange(L) / (0.01 * sr))
    mix /= max(1e-9, np.max(np.abs(mix))) * 1.15
    data = np.stack([mix * 0.97, mix], axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
    return path.exists()


def build(photo: str, lang: str, music: Path, manifest: dict) -> Path | None:
    d = OUT / photo / "story" / lang
    (d / "text").mkdir(parents=True, exist_ok=True)
    textdir = d / "text"
    label = STORY[photo][lang]

    bg1, bg2 = d / "bg1.png", d / "bg2.png"
    if not frame(OUT / photo / "clip_raw.mp4", 1.0, bg1):
        return None
    if not frame(OUT / photo / "clip_raw.mp4", 2.7, bg2):
        return None

    segs = []
    t = d / "00_title.mp4"
    if not card(photo, lang, "title", bg1, textdir, None, t, manifest["index"]):
        return None
    segs.append(t)

    for i, (line, direction) in enumerate(zip(label[2:4], ("in", "out"))):
        raw = d / f"vo_{i+1}.wav"
        if not tts(line, lang, raw):
            return None
        f = d / f"vo_{i+1}_fit.wav"
        if not fit(raw, f, BEAT_SEC - 0.4, PITCH[lang]):
            return None
        seg = d / f"{i+1:02d}_beat.mp4"
        cap = textdir / f"cap_{i+1}.txt"
        if not beat(photo, lang, line, f, seg, cap, direction):
            return None
        segs.append(seg)

    raw = d / "vo_3.wav"
    if not tts(CLOSING[lang], lang, raw):
        return None
    f = d / "vo_3_fit.wav"
    if not fit(raw, f, END_SEC - 0.7, PITCH[lang]):
        return None
    e = d / "99_end.mp4"
    if not card(photo, lang, "end", bg2, textdir, f, e, manifest["index"]):
        return None
    segs.append(e)

    lst = d / "concat.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs), encoding="utf-8")
    base = d / "base.mp4"
    p = run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(lst), "-c", "copy", str(base)])
    if p.returncode != 0:
        return None

    final = OUT / photo / f"story_{lang}.mp4"
    vf = ("vignette=PI/8,noise=alls=3:allf=t+u,"
          f"fade=t=in:st=0:d=0.35,fade=t=out:st={TOTAL_SEC - 0.5:.2f}:d=0.5,"
          "format=yuv420p")
    af = ("[1:a]volume=0.16,afade=t=in:st=0:d=0.9,"
          f"afade=t=out:st={TOTAL_SEC - 1.8:.2f}:d=1.8[mus];"
          "[0:a][mus]amix=inputs=2:duration=first:normalize=0[a]")
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(base), "-i", str(music),
             "-filter_complex", f"[0:v]{vf}[v];{af}",
             "-map", "[v]", "-map", "[a]", "-t", f"{TOTAL_SEC:.3f}",
             "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", "24",
             "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "1", str(final)])
    if p.returncode != 0 or not final.exists():
        return None
    manifest["lines"] = list(label[2:4]) + [CLOSING[lang]]
    manifest["caption_style"] = "burned-in, Noto Sans CJK"
    manifest["output"] = str(final)
    manifest["duration"] = round(dur(final), 2)
    return final


def main() -> int:
    music = DST / "story_music_bed.wav"
    if not music.exists():
        make_music(music, TOTAL_SEC + 1.0)

    photos = sorted(STORY)
    allm = {
        "series": "One City, One Morning — photo stories",
        "format": f"704x1280 vertical, 24fps, {TOTAL_SEC}s each",
        "per_photo_seconds": TOTAL_SEC,
        "cloud_used": False, "lip_sync": False, "synthetic_voice": True,
        "visuals": "existing un-watermarked Wan2.2 synthetic clips, Ken Burns moves",
        "music": "original 90 BPM ambient bed generated locally (numpy)",
        "watermark": False,
        "photos": {},
        "combined": {},
    }
    ok = True
    for idx, photo in enumerate(photos, start=1):
        pm = {"index": idx, "languages": {}}
        for lang in LANGS:
            lm = {"index": idx}
            f = build(photo, lang, music, lm)
            if f:
                lm["duration"] = round(dur(f), 2)
                lm["ok"] = True
            else:
                lm["ok"] = False
                ok = False
            pm["languages"][lang] = lm
            print(photo, lang, "->", lm.get("output"), lm.get("duration"), flush=True)
        allm["photos"][photo] = pm

    for lang in LANGS:
        files = [Path(allm["photos"][p]["languages"][lang]["output"]) for p in photos]
        if not all(f.exists() for f in files):
            continue
        lst = DST / f"story_concat_{lang}.txt"
        lst.write_text("".join(f"file '{f}'\n" for f in files), encoding="utf-8")
        film = DST / f"FILM_stories_{lang}.mp4"
        p = run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                 "-i", str(lst), "-c", "copy", str(film)])
        if p.returncode == 0 and film.exists():
            allm["combined"][lang] = {"output": str(film),
                                      "duration": round(dur(film), 2)}
        else:
            ok = False

    allm["ok"] = ok
    (DST / "story_videos_summary.json").write_text(
        json.dumps(allm, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", DST / "story_videos_summary.json")
    for lang, v in allm["combined"].items():
        print("combined", lang, v["output"], v["duration"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
