"""Cast and synthesize dialogue for a shot-rich local film plan.

Engine (all offline, synthetic voices only):
  * zh / en : sherpa-onnx + Kokoro-82M v1.1-zh, speaker IDs chosen by measured F0
  * yue     : sherpa-onnx VITS Cantonese female voice, conservatively pitch-shifted
              per character (the local Kokoro model does not cover Cantonese)

Casting is data-driven: each plan cast member carries voice_sid / voice_speed
(or yue_pitch for Cantonese) derived from the character's apparent age/gender.
No real person's voice is cloned.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from voice_cast import delivery_speed_factor  # noqa: E402

WORK = Path(os.environ.get("PILOT_WORK", ROOT / "output/wangp_pilot_photo_01"))
MODEL = Path(os.environ.get("PILOT_TTS_MODEL", ROOT / "backends/sherpa-tts/kokoro-multi-lang-v1_1"))
YUE_DIR = ROOT / "backends/sherpa-tts/vits-cantonese-hf-xiaomaiiwn"

SAMPLE_RATE = 48000


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    data = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(data.tobytes())


def duration(path: Path) -> float:
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)])
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def build_tts(lang: str) -> sherpa_onnx.OfflineTts:
    """Build Kokoro for Mandarin/English. Cantonese uses VITS below."""
    is_en = lang == "en"
    lexicon = "lexicon-us-en.txt" if is_en else "lexicon-zh.txt"
    # English does not use the Chinese number/date FSTs.
    fsts = [] if is_en else ["phone-zh.fst", "date-zh.fst", "number-zh.fst"]
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(MODEL / "model.onnx"),
                voices=str(MODEL / "voices.bin"),
                tokens=str(MODEL / "tokens.txt"),
                data_dir=str(MODEL / "espeak-ng-data"),
                dict_dir=str(MODEL / "dict"),
                lexicon=",".join(str(MODEL / f) for f in ("lexicon-us-en.txt", "lexicon-zh.txt")),
            ),
            num_threads=8,
            provider="cpu",
        ),
        rule_fsts=",".join(str(MODEL / f) for f in fsts),
        max_num_sentences=1,
    )
    return sherpa_onnx.OfflineTts(cfg)


def build_yue_tts() -> sherpa_onnx.OfflineTts:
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


def normalize(src: Path, dst: Path, *, pitch: float = 1.0, native_sr: int = SAMPLE_RATE) -> bool:
    """Resample to 48 kHz mono; apply conservative pitch shift when needed.

    The pitch shift must rate-convert at the model's native sample rate
    (Kokoro = 24 kHz, VITS Cantonese = 22.05 kHz), then resample to 48 kHz.
    """
    parts = []
    if abs(pitch - 1.0) > 0.02:
        parts.append(f"asetrate={native_sr}*{pitch:.4f},aresample={native_sr},atempo={1/pitch:.4f}")
    parts += ["highpass=f=70", "lowpass=f=15000"]
    p = run([
        "ffmpeg", "-v", "error", "-y", "-i", str(src),
        "-af", ",".join(parts), "-ar", str(SAMPLE_RATE), "-ac", "1", str(dst),
    ])
    return p.returncode == 0 and dst.exists()


def spoken_text(text: str, lang: str, t2s: Any) -> str:
    """Prepare text for synthesis only (captions keep the original text).

    * zh / yue: the local Cantonese VITS lexicon is simplified-character based,
      so traditional Cantonese captions are converted before synthesis.
    * en: split em/en dashes into commas so Kokoro does not merge adjacent
      words into an out-of-vocabulary token.
    """
    if lang in ("zh", "yue") and t2s is not None:
        return t2s.convert(text)
    if lang == "en":
        s = text.replace("—", ", ").replace("–", ", ")
        s = s.replace("’", "'").replace("‘", "'")
        s = s.replace("“", '"').replace("”", '"')
        return s
    return text


def main() -> int:
    plan = json.loads((WORK / "plan.json").read_text(encoding="utf-8"))
    lang = str(plan.get("language") or "zh")
    cast = {c["id"]: c for c in plan["cast"]}
    voice_dir = WORK / "voice"
    raw_dir = voice_dir / "raw"
    samples_dir = voice_dir / "samples"
    for d in (voice_dir, raw_dir, samples_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:
        from opencc import OpenCC
        t2s = OpenCC("t2s")
    except Exception:
        t2s = None

    tts: Optional[sherpa_onnx.OfflineTts] = None
    yue_tts: Optional[sherpa_onnx.OfflineTts] = None
    if lang == "yue":
        print("[tts] loading sherpa-onnx VITS (Cantonese)", flush=True)
        yue_tts = build_yue_tts()
    else:
        print(f"[tts] loading Kokoro-82M v1.1-zh for language={lang}", flush=True)
        tts = build_tts(lang)
        print(f"[tts] speakers={tts.num_speakers}", flush=True)

    manifest: Dict[str, Any] = {
        "engine": "sherpa-onnx Kokoro-82M-v1.1 (zh/en) + VITS (yue), all local",
        "language": lang,
        "synthetic_voice": True,
        "real_person_voice_cloned": False,
        "lines": [],
    }

    def synthesize(
        text: str,
        member: Dict[str, Any],
        raw: Path,
        out: Path,
        *,
        emotion: Any = "",
        delivery: Any = "",
    ) -> Optional[Dict[str, Any]]:
        backend = str(member.get("voice_backend") or ("sherpa-yue" if lang == "yue" else "kokoro"))
        base_speed = float(member.get("voice_speed") or 0.98)
        speed = round(max(0.78, min(1.18, base_speed * delivery_speed_factor(emotion, delivery))), 3)
        pitch = float(member.get("yue_pitch") or 1.0)
        if backend == "sherpa-yue" or lang == "yue":
            if yue_tts is None:
                return None
            audio = yue_tts.generate(text, sid=0, speed=speed)
        else:
            if tts is None:
                return None
            raw_sid = member.get("voice_sid")
            sid = int(raw_sid) if raw_sid is not None else 13
            audio = tts.generate(text, sid=sid, speed=speed)
        samples = np.array(audio.samples, dtype=np.float32)
        if len(samples) == 0:
            return None
        write_wav(raw, samples, audio.sample_rate)
        ok = normalize(raw, out, pitch=pitch, native_sr=int(audio.sample_rate))
        if not ok:
            return None
        return {
            "backend": backend,
            "speaker_id": (None if (backend == "sherpa-yue" or lang == "yue") else int(member.get("voice_sid") if member.get("voice_sid") is not None else 13)),
            "base_speed": base_speed,
            "speed": speed,
            "pitch": round(pitch, 3),
            "duration_s": round(duration(out), 3),
        }

    # Audition samples make casting easy to QA before rendering.
    audition = {
        "zhou": "一张报纸，要先对得起这条街。",
        "lin": "这封信，得有人去回。",
        "xiaoyu": "树长大了，就会记得今天。",
        "akai": "今天的新闻，有你们。",
        "apo": "瓶子别扔，攒着，能换一盆花。",
        "narrator": "一座城的一天，从一张报纸开始。",
        "love": "能带我走吗？",
        "time": "让我带你走吧。",
    }
    for cid, text in audition.items():
        if cid not in cast:
            continue
        c = cast[cid]
        meta = synthesize(spoken_text(text, lang, t2s), c, samples_dir / f"{cid}_raw.wav", samples_dir / f"{cid}.wav")
        if meta:
            (samples_dir / f"{cid}.txt").write_text(
                f"{c['name']} / {c['role']}\nbackend={meta['backend']} sid={meta['speaker_id']} speed={meta['speed']}\n{text}\n",
                encoding="utf-8",
            )

    total = 0.0
    for shot in plan["shots"]:
        for n, line in enumerate(shot.get("lines", []), 1):
            who = str(line.get("who") or "narrator")
            c = cast.get(who) or next((x for x in cast.values() if x.get("id") == "narrator"), None)
            if not c:
                continue
            stem = f"{shot['id']}_{n:02d}_{who}"
            raw = raw_dir / f"{stem}.wav"
            out = voice_dir / f"line_{stem}.wav"
            text = str(line.get("text") or "").strip()
            if not text:
                continue
            meta = synthesize(
                spoken_text(text, lang, t2s),
                c,
                raw,
                out,
                emotion=line.get("emotion", ""),
                delivery=line.get("delivery", ""),
            )
            if not meta:
                print(f"[tts] FAILED {stem}", flush=True)
                continue
            total += float(meta["duration_s"])
            print(
                f"[tts] {stem}: {meta['duration_s']:.2f}s backend={meta['backend']} "
                f"speed={meta['speed']} pitch={meta['pitch']}",
                flush=True,
            )
            manifest["lines"].append({
                "shot": shot["id"],
                "n": n,
                "who": who,
                "name": c.get("name"),
                "role": c.get("role"),
                "age_years": c.get("age_years"),
                "apparent_gender": c.get("apparent_gender"),
                "voice_target": c.get("voice_target"),
                "voice_style": c.get("voice_style"),
                "text": text,
                "emotion": line.get("emotion", ""),
                "delivery": line.get("delivery", ""),
                "at": float(line.get("at", 0.3)),
                **meta,
                "wav": str(out.relative_to(WORK)),
            })

    (voice_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[tts] {len(manifest['lines'])} lines, speech total {total:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
