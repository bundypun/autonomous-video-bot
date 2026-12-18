"""Honest workflow test: 'whether it can work'.

Runs ONLY what is safe on a shared, busy PC. No cloud. No shared-GPU render.
No faked film. Blocked stages are expected to REFUSE honestly. CPU-only Phase-1.

Usage (venv active):  python scripts/test_workflow.py
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ollama_client import OllamaClient, extract_json  # noqa: E402
from adapters.video import BlockedVideoBackend  # noqa: E402
from adapters.tts import BlockedTTSBackend  # noqa: E402
from adapters.lipsync import BlockedLipSyncBackend  # noqa: E402
from assemble import concat_and_mux  # noqa: E402
from image_util import extract_frame, ffmpeg_available  # noqa: E402
from story import extract_story  # noqa: E402
from script import write_script  # noqa: E402
from languages import VERSION_KEYS, face_for  # noqa: E402

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
STYLE_REF = os.path.expanduser(os.environ.get("STYLE_REFERENCE", "~/Desktop/589916970.mp4"))
WORK = ROOT / "output" / "_test"


def _mk_clip(path: Path, color: str, freq: int) -> None:
    subprocess.run(
        [FFMPEG, "-y", "-v", "error",
         "-f", "lavfi", "-i", f"color=c={color}:s=128x72:d=1",
         "-f", "lavfi", "-i", f"sine=frequency={freq}:d=1",
         "-shortest", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


def _mk_audio(path: Path) -> None:
    subprocess.run(
        [FFMPEG, "-y", "-v", "error",
         "-f", "lavfi", "-i", "sine=frequency=220:d=2", str(path)],
        check=True,
    )


async def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    notes: list = []

    # ---- A) strict JSON / hardening ----
    try:
        ok = extract_json('<think>garbage {} </think> noise {"ok": 1}') == {"ok": 1}
        results["A_extract_json_think_last_object"] = ok
    except Exception as e:
        results["A_extract_json_think_last_object"] = False
        notes.append(f"A failed: {e}")

    # ---- B) blocked adapters REFUSE honestly (no fake output) ----
    async def _blocked() -> dict:
        out = {}
        try:
            await BlockedVideoBackend().render_scene(
                {"index": 1}, face_directive="", style_fragment="", out_path=WORK / "v.mp4")
            out["video"] = False
        except NotImplementedError:
            out["video"] = True
        try:
            await BlockedTTSBackend().synthesize("x", language="cantonese", voice="", out_path=WORK / "a.wav")
            out["tts"] = False
        except NotImplementedError:
            out["tts"] = True
        try:
            await BlockedLipSyncBackend().sync(WORK / "v.mp4", WORK / "a.wav", out_path=WORK / "l.mp4")
            out["lipsync"] = False
        except NotImplementedError:
            out["lipsync"] = True
        return out

    results["B_blocked_adapters_refuse"] = await _blocked()

    # ---- C) ffmpeg assembly UNIT TEST on tiny synthetic clips (NOT a film) ----
    try:
        c1, c2, au = WORK / "c1.mp4", WORK / "c2.mp4", WORK / "a.mp3"
        _mk_clip(c1, "red", 440)
        _mk_clip(c2, "blue", 550)
        _mk_audio(au)
        out = concat_and_mux([c1, c2], au, WORK / "assembled_TEST.mp4")
        results["C_ffmpeg_assemble_unit_test"] = out.exists() and out.stat().st_size > 0
        results["C_output_is_test_not_film"] = True
        notes.append(f"C produced test assembly {out} ({out.stat().st_size} bytes); NOT a generated film")
    except Exception as e:
        results["C_ffmpeg_assemble_unit_test"] = False
        notes.append(f"C failed: {e}")

    # ---- D) CPU-only local Phase-1 on shared PC (num_gpu=0, keep_alive=0s) ----
    results["D_cpu_only_phase1"] = {}
    try:
        client = OllamaClient()
        results["D_ollama_health"] = await client.health()
        img = WORK / "frame.jpg"
        if not (STYLE_REF and os.path.exists(STYLE_REF) and ffmpeg_available()):
            raise RuntimeError(f"need ffmpeg + reference at {STYLE_REF}")
        extract_frame(STYLE_REF, str(img), 1.0)

        story = await extract_story(
            client, str(img), vision_model="llava",
            num_gpu=0, keep_alive="0s",  # shared-GPU safe: CPU + unload
        )
        script = await write_script(
            client, story, style_reference=STYLE_REF, style_json={},
            script_model="qwen3:4b", num_gpu=0, keep_alive="0s",
        )
        versions = script.get("versions", {})
        results["D_cpu_only_phase1"] = {
            "story_found": bool(story.get("story_found")),
            "has_summary": bool(story.get("summary")),
            "real_person_detected_flag_honest": isinstance(story.get("real_person_detected", story.get("characters")), (bool, list)),
            "scenes": len(script.get("scenes", [])),
            "version_keys": sorted(versions.keys()),
            "mandarin_face": versions.get("mandarin", {}).get("face"),
            "english_face": versions.get("english", {}).get("face"),
            "cantonese_face": versions.get("cantonese", {}).get("face"),
            "cantonese_dialogue_count": len(versions.get("cantonese", {}).get("dialogue", [])),
            "face_rule": {k: face_for(k) for k in VERSION_KEYS},
            "synthetic": True,
            "no_cloning": True,
            "num_gpu": 0,
        }
        (WORK / "phase1_cpu_story.json").write_text(json.dumps(story, ensure_ascii=False, indent=2), encoding="utf-8")
        (WORK / "phase1_cpu_script.json").write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        results["D_cpu_only_phase1"] = {"error": f"{type(e).__name__}: {e}"}
        notes.append(f"D failed: {e}")

    # ---- E) honest end-to-end verdict ----
    results["E_end_to_end_film_generated"] = False  # can't verify on shared GPU + missing backends
    results["E_pro_grade_claim"] = False

    print("=== WORKFLOW TEST RESULTS ===")
    print(json.dumps({"results": results, "notes": notes}, ensure_ascii=False, indent=2))

    # exit nonzero if core verifiable parts failed
    core_ok = (
        results.get("A_extract_json_think_last_object") is True
        and all(results["B_blocked_adapters_refuse"].values())
        and results.get("C_ffmpeg_assemble_unit_test") is True
        and isinstance(results.get("D_cpu_only_phase1"), dict)
        and "error" not in results["D_cpu_only_phase1"]
    )
    print("\nCORE_VERIFIABLE_OK:", core_ok)
    print("END_TO_END_FILM: NOT generated/verified (see E_*; shared GPU + missing backends + no reference voice)")
    return 0 if core_ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
