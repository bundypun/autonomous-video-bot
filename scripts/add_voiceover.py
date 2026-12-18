"""Add real LOCAL voiceover (no cloud) to the rendered photo videos.

Voices are fully offline/synthetic, matched to each character's apparent age/gender:
- English: Piper en_US (ryan = adult male, amy = adult female)
- Mandarin: Piper zh_CN (huayan), pitch-matched for age/gender
- Cantonese: sherpa-onnx VITS (xiaomaiiwn), pitch-matched for age/gender

Pitch shift is used only to approximate age/gender because Piper ships a single
Mandarin voice and the Cantonese model is female. This is synthetic narration,
not a clone of any real person, and not lip-sync.

Outputs per photo: video_en.mp4 / video_zh.mp4 / video_yue.mp4
Combined: FILM_all_photos_{en,zh,yue}.mp4
"""
from __future__ import annotations

import json
import re
import struct
import subprocess
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/video_tasks"
PIPER = ROOT / ".venv/bin/piper"
PIper_EN_M = ROOT / "backends/piper-voices/en_US-ryan-high.onnx"
PIPER_EN_F = ROOT / "backends/piper-voices/en_US-amy-medium.onnx"
PIPER_ZH = ROOT / "backends/piper-voices/zh_CN-huayan-medium.onnx"
YUE_DIR = ROOT / "backends/sherpa-tts/vits-cantonese-hf-xiaomaiiwn"
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

TARGET_SEC = 3.25  # video is 3.375 s

# label: (gender, pitch for zh/yue, pitch for en)
PERSONA = {
    "photo_01": ("male", 0.86, 1.00),   # man, 45
    "photo_02": ("female", 1.00, 1.00), # journalist, late 20s
    "photo_03": ("female", 0.98, 1.00), # community worker, 36
    "photo_04": ("male", 0.84, 0.96),   # man in street, 50
    "photo_05": ("female", 1.00, 1.00), # reporter, 34
    "photo_06": ("female", 0.96, 0.97), # mother, 42
    "photo_07": ("male", 0.82, 0.93),   # editor, 61
}

LINES = {
    "photo_01": {
        "en": "Forty-five. The morning paper still feels like hope.",
        "zh": "四十五岁，晨报还是让我心里有光。",
        "yue": "四十五歲，晨報仍然令我心裏有光。",
    },
    "photo_02": {
        "en": "Late twenties. I chase the truth, one post at a time.",
        "zh": "二十八岁，我一条一条追着真相。",
        "yue": "二十八歲，我每日追尋真相。",
    },
    "photo_03": {
        "en": "Thirty-six. This whole market knows my name.",
        "zh": "三十六岁，这个菜市场都认识我。",
        "yue": "三十六歲，呢個街市人人都識我。",
    },
    "photo_04": {
        "en": "Fifty. Same street, same bag, same quiet pride.",
        "zh": "五十岁，同一条街，同一个袋子，一样的骄傲。",
        "yue": "五十歲，同一段街，同一個袋，一樣的驕傲。",
    },
    "photo_05": {
        "en": "Thirty-four. Some stories begin where the tape ends.",
        "zh": "三十四岁，有些故事从警戒线外开始。",
        "yue": "三十四歲，有些故事由封鎖線外開始。",
    },
    "photo_06": {
        "en": "Forty-two. This noisy little home is everything.",
        "zh": "四十二岁，这个吵闹的小家就是全部。",
        "yue": "四十二歲，呢個熱鬧嘅家就是全部。",
    },
    "photo_07": {
        "en": "Sixty-one. Ink, hot tea, and one last deadline.",
        "zh": "六十一岁，墨香、热茶、最后一个截稿日。",
        "yue": "六十一歲，墨香、熱茶、最後一個截稿日。",
    },
}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def dur(path: Path) -> float:
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)])
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def piper(text: str, model: Path, wav: Path) -> bool:
    p = subprocess.run([str(PIPER), "-m", str(model), "-f", str(wav)],
                       input=text.encode("utf-8"), capture_output=True)
    return p.returncode == 0 and wav.exists() and dur(wav) > 0.3


def cantonese(text: str, wav: Path) -> bool:
    import sherpa_onnx
    try:
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(YUE_DIR / "vits-cantonese-hf-xiaomaiiwn.onnx"),
                    lexicon=str(YUE_DIR / "lexicon.txt"),
                    tokens=str(YUE_DIR / "tokens.txt")),
                num_threads=2, provider="cpu"),
            rule_fsts=str(YUE_DIR / "rule.fst"),
            max_num_sentences=1)
        audio = sherpa_onnx.OfflineTts(cfg).generate(text, sid=0, speed=1.0)
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(audio.sample_rate)
            w.writeframes(struct.pack("<%dh" % len(audio.samples),
                         *[int(max(-1, min(1, s)) * 32767) for s in audio.samples]))
        return dur(wav) > 0.3
    except Exception as e:
        print("  yue tts failed:", e)
        return False


def fit(src: Path, dst: Path, pitch: float) -> tuple[bool, float]:
    """Pitch-match, time-fit to TARGET_SEC, pad, fade, normalize."""
    d = dur(src)
    if d <= 0:
        return False, 0.0
    parts = []
    if abs(pitch - 1.0) > 0.02:
        parts.append(f"asetrate=22050*{pitch},aresample=22050,atempo={1/pitch:.5f}")
    tempo = 1.0
    if d > TARGET_SEC:
        tempo = min(1.45, d / TARGET_SEC)
        parts.append(f"atempo={tempo:.5f}")
    parts.append("apad")
    parts.append("loudnorm=I=-16:TP=-2:LRA=11")
    parts.append("afade=t=in:st=0:d=0.05")
    parts.append("afade=t=out:st=%0.3f:d=0.12" % max(0.1, TARGET_SEC - 0.12))
    filt = ",".join(parts)
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", filt,
             "-ar", "44100", "-ac", "1", "-t", f"{TARGET_SEC:.3f}", str(dst)])
    return p.returncode == 0 and dst.exists(), tempo


def esc(t: str) -> str:
    return (t.replace("\\", r"\\").replace("'", r"\'")
             .replace(":", r"\:").replace("%", r"\%"))


def wrap_en(t: str, width: int = 34) -> str:
    if len(t) <= width:
        return t
    words, lines, cur = t.split(), [], ""
    for w in words:
        if len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "\n".join(lines)


def mux(label: str, lang: str, vo: Path, subtitle: str) -> bool:
    src = OUT / label / "clip_raw.mp4"
    dst = OUT / label / f"video_{lang}.mp4"
    text = wrap_en(subtitle) if lang == "en" else subtitle
    subfile = OUT / label / "voiceover" / f"{lang}_sub.txt"
    subfile.write_text(text, encoding="utf-8")
    draw = (
        f"drawtext=fontfile={CJK_FONT}:textfile='{subfile}'"
        ":fontcolor=white:fontsize=27:line_spacing=6:box=1:boxcolor=black@0.55:"
        "boxborderw=10:x=(w-tw)/2:y=h*0.80"
    )
    vivid = "eq=contrast=1.08:saturation=1.28:gamma=1.02,unsharp=5:5:0.5:5:5:0.0"
    vf = vivid + "," + draw
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-i", str(vo),
             "-vf", vf, "-map", "0:v", "-map", "1:a",
             "-c:v", "libx264", "-preset", "medium", "-crf", "19",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
             "-shortest", str(dst)])
    return p.returncode == 0 and dst.exists()


def assemble(lang: str) -> bool:
    clips = [OUT / f"photo_{i:02d}" / f"video_{lang}.mp4" for i in range(1, 8)]
    clips = [c for c in clips if c.exists()]
    if len(clips) != 7:
        return False
    lst = OUT / f"_concat_{lang}.txt"
    lst.write_text("".join(f"file '{c}'\n" for c in clips))
    p = run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(lst), "-c", "copy", str(OUT / f"FILM_all_photos_{lang}.mp4")])
    return p.returncode == 0


def main() -> int:
    manifest = {}
    for label, langs in LINES.items():
        d = OUT / label
        vd = d / "voiceover"
        vd.mkdir(parents=True, exist_ok=True)
        gender, pitch_zh, pitch_en = PERSONA[label]
        manifest[label] = {}
        for lang, text in langs.items():
            raw = vd / f"{lang}_raw.wav"
            if lang == "en":
                ok = piper(text, PIper_EN_M if gender == "male" else PIPER_EN_F, raw)
                pitch = pitch_en
                engine = "piper en_US-" + ("ryan-high" if gender == "male" else "amy-medium")
            elif lang == "zh":
                ok = piper(text, PIPER_ZH, raw)
                pitch = pitch_zh
                engine = "piper zh_CN-huayan-medium (+pitch)"
            else:
                ok = cantonese(text, raw)
                pitch = pitch_zh
                engine = "sherpa-onnx vits-cantonese-xiaomaiiwn (+pitch)"
            fitted = vd / f"{lang}.wav"
            tempo = 0.0
            if ok:
                ok, tempo = fit(raw, fitted, pitch)
            muxed = mux(label, lang, fitted, text) if ok else False
            manifest[label][lang] = {
                "text": text,
                "engine": engine,
                "voice_gender": gender,
                "pitch_factor": pitch,
                "tempo_to_fit": round(tempo, 3),
                "tts_ok": ok,
                "muxed": muxed,
                "video": str(OUT / label / f"video_{lang}.mp4") if muxed else None,
            }
            print(f"[{label}][{lang}] tts={ok} mux={muxed} tempo={tempo:.2f}", flush=True)

    films = {lang: assemble(lang) for lang in ("en", "zh", "yue")}
    summary = {
        "languages": ["en", "zh", "yue"],
        "voiceover_done": all(v[l]["muxed"] for v in manifest.values() for l in ("en", "zh", "yue")),
        "lip_sync_done": False,
        "cloud_used": False,
        "synthetic_voice": True,
        "real_person_voice_cloned": False,
        "note": "Synthetic offline TTS; pitch-shifted to match apparent age/gender. Not impersonation, not lip-sync.",
        "combined_films": {k: (str(OUT / f"FILM_all_photos_{k}.mp4") if v else None) for k, v in films.items()},
        "per_photo": manifest,
    }
    (OUT / "voiceover_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("voiceover_done", "lip_sync_done", "cloud_used",
                       "combined_films")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
