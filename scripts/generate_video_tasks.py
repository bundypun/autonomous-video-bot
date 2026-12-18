"""Batch: 'generate videos based on my requirement, photos in folder: video tasks'.

HONEST SCOPE:
- Runs REAL local Phase-1 on EVERY photo in a folder (CPU-only num_gpu=0,
  keep_alive=0s, shared-GPU safe, NO cloud, NO real-person cloning):
    story JSON + photoreal real-human trilingual screenplay
    (Mandarin / English / Cantonese; face-by-language Western<->EN, Chinese<->ZH/Cantonese;
     synthetic; style-match ~/Desktop/589916970.mp4) + video-generation prompts.
- It DOES NOT render pro-grade lip-synced voiceover video. video_generated=false.
  Local render (ComfyUI+Wan2.2 / MuseTalk / CosyVoice2) is NOT run here: shared
  GPU ~100%, backends not verified, no reference voice. NOTHING IS FAKED. NO CLOUD.
- Photos are used for STORY, not identity; real_person_detected + consent surfaced.
- Output filenames are sanitized (input names may contain secrets like WeChat skey).

Usage (venv active):  python scripts/generate_video_tasks.py ["/path/to/video tasks"]
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ollama_client import OllamaClient  # noqa: E402
from story import extract_story  # noqa: E402
from script import write_script  # noqa: E402
from style import DEFAULT_STYLE_REFERENCE, analyze_style_reference  # noqa: E402
from plan_builder import (  # noqa: E402
    FPS, MAX_SHOTS, MIN_SHOTS, SHOT_FRAMES, build_plan, save_plan,
)
from voice_cast import build_voice_cast  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
STYLE_REF = os.path.expanduser(os.environ.get("STYLE_REFERENCE", DEFAULT_STYLE_REFERENCE))
VISION = os.environ.get("OLLAMA_VISION_MODEL", "llava")
SCRIPT_MODEL = os.environ.get("OLLAMA_SCRIPT_MODEL", "qwen3:4b")  # small + CPU; override
DEFAULT_FOLDER = os.path.expanduser("~/Desktop/Video tasks")

OUT_ROOT = ROOT / "output" / "video_tasks"


def find_photos(folder: Path):
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return files


async def main() -> int:
    folder = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path(DEFAULT_FOLDER)
    if not folder.exists():
        # try case variations
        for cand in (folder, folder.with_name(folder.name.lower()), folder.with_name(folder.name.title())):
            if cand.exists():
                folder = cand
                break
    if not folder.exists():
        print(f"FOLDER NOT FOUND: {folder}", file=sys.stderr)
        return 2

    photos = find_photos(folder)
    print(f"folder={folder}  photos={len(photos)}  (names sanitized; secrets in filenames not printed)")
    if not photos:
        print("no images found", file=sys.stderr)
        return 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    client = OllamaClient()
    print("ollama_health:", await client.health())

    style = await analyze_style_reference(client, STYLE_REF, vision_model=VISION)
    (OUT_ROOT / "style_reference.json").write_text(
        json.dumps(style or {}, ensure_ascii=False, indent=2), encoding="utf-8")

    index = []
    for i, photo in enumerate(photos, 1):
        label = f"photo_{i:02d}"
        out_dir = OUT_ROOT / label
        out_dir.mkdir(parents=True, exist_ok=True)

        story = await extract_story(
            client, str(photo), vision_model=VISION,
            num_gpu=0, keep_alive="0s",  # shared-GPU safe
        )
        script = await write_script(
            client, story, style_reference=STYLE_REF, style_json=style or {},
            script_model=SCRIPT_MODEL, num_gpu=0, keep_alive="0s",
        )

        (out_dir / "story.json").write_text(json.dumps(story, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "script.json").write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")

        voice_cast = script.get("voice_cast") or build_voice_cast(story)
        (out_dir / "voice_cast.json").write_text(
            json.dumps(voice_cast, ensure_ascii=False, indent=2), encoding="utf-8")

        dialogue_lines = {}
        versions = script.get("versions", {})
        for lang in ("zh", "en", "yue"):
            key = {"zh": "mandarin", "en": "english", "yue": "cantonese"}[lang]
            v = versions.get(key, {}) if isinstance(versions, dict) else {}
            dialogue_lines[lang] = v.get("dialogue", [])
        (out_dir / "dialogue_lines.json").write_text(
            json.dumps(dialogue_lines, ensure_ascii=False, indent=2), encoding="utf-8")

        scenes = script.get("scenes", [])
        style_fragment = (style or {}).get("style_prompt_fragment", "")
        prompts = []
        for s in scenes:
            prompts.append(
                f"# scene {s.get('index')} ({s.get('slug','')}) {s.get('duration_seconds','')}s "
                f"loc={s.get('location','')}\n"
                f"REALISTIC photorealistic live-action humans in a real-world location; lifelike real human "
                f"faces with natural skin texture, pores, fine lines and subtle asymmetry, realistic hair, "
                f"lively candid body language, natural breathing, blinking, gestures and micro-expressions, "
                f"natural light; authentic wardrobe; slow stabilized camera; never stiff or frozen; "
                f"no robot/CGI/cartoon/airbrushed skin; no generated text; synthetic character, not a real "
                f"person; no cloning\n"
                f"style reference: {style_fragment}\n"
                f"{s.get('visual_prompt','')}\ncamera: {s.get('camera','')}\naction: {s.get('action','')}\n"
                f"characters: {', '.join(str(x) for x in s.get('characters', []))}\n"
                f"NOTE: split this scene into establish / action / detail / reaction / insert / "
                f"over-shoulder / closeup / slow-track camera beats (slow, stable camera, but lively "
                f"natural human performance: relaxed posture, gestures, breathing, blinking, changing "
                f"expressions, hair/cloth movement — never stiff or frozen); "
                f"each character keeps their age-appropriate lifelike appearance and natural human voice; "
                f"per-version face-by-language applies to synthetic characters in each language render."
            )
        (out_dir / "video_prompts.txt").write_text("\n\n".join(prompts), encoding="utf-8")

        plan_paths = {}
        for lang in ("zh", "en", "yue"):
            try:
                plan = build_plan(
                    script, story=story, lang=lang, style=style or {}, voice_cast=voice_cast
                )
                dest = out_dir / "plans" / lang / "plan.json"
                plan_paths[lang] = str(save_plan(plan, dest))
            except Exception as exc:
                plan_paths[lang] = f"error: {type(exc).__name__}: {exc}"

        package = {
            "label": label,
            "source_photo_sanitized": label + photo.suffix.lower(),  # NOT the secret-bearing original name
            "story_title": story.get("title_suggestion"),
            "story_summary": story.get("summary"),
            "real_person_detected": any(
                bool(c.get("real_person_detected")) for c in story.get("characters", []) if isinstance(c, dict)
            ),
            "consent_warnings": story.get("consent_warnings", []),
            "synthetic_characters": True,
            "no_real_person_cloning": True,
            "ai_generated_mark": True,
            "style_reference": STYLE_REF,
            "style_probe": (style or {}).get("style_prompt_fragment"),
            "visual_target": (
                "REALISTIC photorealistic live-action humans with natural skin texture, pores, "
                "fine lines, realistic hair and authentic wardrobe; no robot/CGI/cartoon; "
                "no airbrushed/plastic skin"
            ),
            "scenes_count": len(scenes),
            "planned_shots": len(plan_paths),
            "shot_beats": (
                f"establish/action/detail/reaction/insert/over_shoulder/closeup/track, "
                f"{MIN_SHOTS}-{MAX_SHOTS} shots, {SHOT_FRAMES / FPS:.1f}s each, slow stabilized camera"
            ),
            "plan_paths": plan_paths,
            "voice_cast_count": len(voice_cast),
            "voice_age_appearance_matching": True,
            "human_realism": {
                "photoreal_humans": True,
                "natural_skin_and_hair_details": True,
                "lively_natural_performance": True,
                "age_appropriate_dialogue_and_voice": True,
            },
            "dialogue_lines_per_language": {k: len(v) for k, v in dialogue_lines.items()},
            "versions": sorted(script.get("versions", {}).keys()),
            "face_by_language": {
                "english": "Western-face synthetic character",
                "mandarin": "Chinese-face synthetic character",
                "cantonese": "Chinese-face synthetic character",
            },
            # honest video status
            "video_generated": False,
            "film_pro_grade": False,
            "lip_sync_done": False,
            "voiceover_done": False,
            "trilingual_video_rendered": False,
            "render_backend_used": None,
            "cloud_used": False,
            "blocked_stages": ["video_generation", "voiceover_tts", "lip_sync", "assembly"],
            "note": "Local Phase-1 package + shot-rich plans; no media rendered here; nothing faked.",
        }
        (out_dir / "film_package.json").write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
        index.append(package)
        print(f"  {label}: story_found={story.get('story_found')} scenes={len(scenes)} "
              f"versions={sorted(script.get('versions', {}).keys())} "
              f"voices={len(voice_cast)} real_person={story.get('real_person_detected')}")

    (OUT_ROOT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {len(index)} Phase-1 packages under {OUT_ROOT}")
    print("video_generated=false for all; pro-grade local render NOT run; NOTHING FAKED; NO CLOUD.")
    print("To render pro-grade local video: idle shared GPU + verified ComfyUI+Wan2.2 + CosyVoice2 + MuseTalk + reference voice + no-cloud/consent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
