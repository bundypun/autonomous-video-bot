"""Render REAL local videos from the photos in "Video tasks" using Wan2.2 TI2V-5B.

What this actually does (no fake, no cloud):
- For each photo, generate a 3.4s vertical (704x1280, 24fps) clip locally with
  Wan2.2-TI2V-5B (text-to-video) from a story-derived cinematic prompt.
- Overlay a visible "AI-GENERATED" watermark.
- Concatenate the 7 clips into one film.

What it does NOT do (honest limits):
- No voiceover / TTS (CosyVoice2 weights + consented reference voice not installed).
- No lip-sync (MuseTalk weights not installed).
- No Mandarin/English/Cantonese audio versions.
- Not "pro-grade"; 5B model, 35 steps, 3.4s clips.
- Does not animate the real people in the source photos (text-to-video, synthetic
  characters only), to avoid turning real faces into synthetic video without consent.

Shared-GPU safety: each clip is launched through scripts/gpu_guard.sh; if GPU 0 is
busy it waits, then gives up honestly instead of disturbing other users.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / "backends/.torch-smoke/bin/python"
GEN = ROOT / "backends/Wan2.2/generate.py"
CKPT = ROOT / "backends/ComfyUI/models/Wan2.2-TI2V-5B"
GUARD = ROOT / "scripts/gpu_guard.sh"
OUT = ROOT / "output/video_tasks"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

GPU = os.environ.get("WAN_GPU", "0")
SIZE = "704*1280"
FRAMES = 81
STEPS = 35
SEED = 42

PROMPTS = {
    "photo_01": "Photoreal cinematic vertical close-up of a Chinese man in his forties reading a fresh local newspaper at a small breakfast stall on a Chinese city street at dawn; steam rises from a cup of soy milk; he turns a page; soft morning light, shallow depth of field, natural skin texture, documentary realism, subtle handheld camera push-in.",
    "photo_02": "Photoreal cinematic vertical shot of a young Chinese woman journalist in a modest newsroom, scrolling a social-media feed on her phone and typing a reply; colleagues and monitors softly blurred behind her; warm fluorescent light, realistic skin texture, documentary realism, slow dolly-in.",
    "photo_03": "Photoreal cinematic vertical documentary shot of a Chinese community social worker in a simple uniform walking through a bustling wet market, greeting vegetable vendors and an elderly shopper; steam, awnings and morning sunlight, natural motion, shallow depth of field, handheld follow shot.",
    "photo_04": "Photoreal cinematic vertical shot of an ordinary Chinese man carrying a shopping bag, walking along a busy neighbourhood street lined with small shops and Chinese signs; scooters pass by, overcast daylight, natural gait, realistic skin texture, documentary style, slow tracking shot.",
    "photo_05": "Photoreal cinematic vertical shot of two Chinese reporters at a quiet city park at grey dawn, looking toward a distant cordoned area with police tape from a respectful distance; fallen leaves, muted colours, tense quiet mood, realistic faces, handheld camera.",
    "photo_06": "Photoreal cinematic vertical warm family scene in a Chinese apartment: a father reads a picture book to his young daughter on the sofa while the mother cooks in the kitchen and the grandmother knits; cozy tungsten light, natural skin texture, gentle camera drift, shallow depth of field.",
    "photo_07": "Photoreal cinematic vertical shot of a Chinese newspaper editor at a cluttered desk late at night, reviewing page proofs by a desk lamp while the newsroom is blurred behind him; he sips tea and marks a page with a pen; realistic skin texture, cinematic lighting, slow push-in.",
}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def busy():
    r = run(["nvidia-smi", "-i", GPU, "--query-gpu=memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"])
    try:
        free, util = [int(x.strip()) for x in r.stdout.split(",")]
    except Exception:
        return True, 0, 100
    return (util > 35 or free < 20000), free, util


def gen_clip(label: str, prompt: str) -> tuple[bool, str]:
    out_dir = OUT / label
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "clip_raw.mp4"
    if raw.exists() and raw.stat().st_size > 100_000:
        return True, "already rendered"
    cmd = [
        "bash", str(GUARD), GPU, "20000", "35", "--",
        str(PY), str(GEN),
        "--task", "ti2v-5B", "--size", SIZE,
        "--frame_num", str(FRAMES), "--sample_steps", str(STEPS),
        "--base_seed", str(SEED), "--offload_model", "True",
        "--ckpt_dir", str(CKPT), "--prompt", prompt,
        "--save_file", str(raw),
    ]
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    # wait for an idle-ish window, but never disturb others
    for attempt in range(20):
        is_busy, free, util = busy()
        if not is_busy:
            break
        if attempt == 0:
            print(f"  {label}: GPU {GPU} busy (free={free}MiB util={util}%), waiting...", flush=True)
        time.sleep(30)
    else:
        return False, f"GPU stayed busy (free={free}MiB util={util}%); skipped, no disruption"

    log = out_dir / "render.log"
    with log.open("w") as fh:
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if p.returncode != 0 or not raw.exists():
        tail = log.read_text(errors="replace")[-600:]
        return False, f"render failed rc={p.returncode}: {tail}"
    return True, "rendered"


def watermark(label: str) -> bool:
    d = OUT / label
    raw, final = d / "clip_raw.mp4", d / "video.mp4"
    filt = (
        f"drawtext=fontfile={FONT}:text='AI-GENERATED':fontcolor=white@0.85:"
        "fontsize=26:box=1:boxcolor=black@0.45:boxborderw=8:"
        "x=w-tw-18:y=h-th-22"
    )
    p = run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-vf", filt,
             "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-pix_fmt", "yuv420p", "-an", str(final)])
    return p.returncode == 0 and final.exists()


def assemble() -> bool:
    clips = [OUT / f"photo_{i:02d}" / "video.mp4" for i in range(1, 8)]
    clips = [c for c in clips if c.exists()]
    if not clips:
        return False
    lst = OUT / "_concat.txt"
    lst.write_text("".join(f"file '{c}'\n" for c in clips))
    p = run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(lst), "-c", "copy", str(OUT / "FILM_all_photos.mp4")])
    return p.returncode == 0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    style = ROOT / "output/video_tasks/style_reference.json"
    results = {}
    for i in range(1, 8):
        label = f"photo_{i:02d}"
        prompt = PROMPTS[label]
        print(f"[{label}] generating...", flush=True)
        ok, msg = gen_clip(label, prompt)
        print(f"[{label}] {msg}", flush=True)
        wm = watermark(label) if ok else False
        results[label] = {"render_ok": ok, "watermarked": wm, "message": msg}

        story = json.loads((OUT / label / "story.json").read_text()) if (OUT / label / "story.json").exists() else {}
        manifest = {
            "label": label,
            "source_photo_sanitized": f"{label}.jpeg",
            "method": "Wan2.2-TI2V-5B local text-to-video (synthetic characters)",
            "resolution": "704x1280",
            "fps": 24,
            "frames": FRAMES,
            "duration_seconds": round(FRAMES / 24, 3),
            "sample_steps": STEPS,
            "seed": SEED,
            "video_generated": bool(ok),
            "watermarked_ai_generated": bool(wm),
            "cloud_used": False,
            "real_people_animated": False,
            "note": "Text-to-video from a story prompt; source photo was not used as a video frame / not face-animated.",
            "voiceover_done": False,
            "lip_sync_done": False,
            "trilingual_audio_versions": False,
            "pro_grade": False,
            "style_reference": str(style) if style.exists() else None,
        }
        (OUT / label / "video_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    film_ok = assemble()
    summary = {
        "photos": 7,
        "videos_rendered": sum(1 for r in results.values() if r["watermarked"]),
        "combined_film": film_ok,
        "combined_film_path": str(OUT / "FILM_all_photos.mp4") if film_ok else None,
        "backend": "Wan2.2-TI2V-5B (local, GPU0 via gpu_guard)",
        "cloud_used": False,
        "voiceover_done": False,
        "lip_sync_done": False,
        "trilingual_audio_versions": False,
        "pro_grade": False,
        "results": results,
    }
    (OUT / "render_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
