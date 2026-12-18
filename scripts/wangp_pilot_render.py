"""Render the photo_01 pilot shot list with WanGP (Wan2.2 TI2V 5B), locally.

- Reads output/wangp_pilot_photo_01/plan.json
- Uses WanGP's in-process Python API (shared.api) so the model stays loaded
- One clip per shot, 1280x704; length comes from plan shot_frames / shot["frames"]
  (defaults to 121 frames = 5.04 s @ 24 fps for older plans)
- Resumable: existing shots/sXX.mp4 are skipped
- Must be launched through scripts/gpu_guard.sh (or scripts/pilot_run_when_free.sh)

No cloud. Synthetic characters only: prompts are text-to-video and never use
the source photo or any real person's face as a reference.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WANGP = ROOT / "backends/WanGP"
WORK = Path(os.environ.get("PILOT_WORK", ROOT / "output/wangp_pilot_photo_01"))
SHOTS = WORK / "shots"

sys.path.insert(0, str(WANGP))


def log(msg: str) -> None:
    print(f"[pilot] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=0, help="override frames; 0 = use plan shot_frames/shot frames")
    ap.add_argument("--only", default="", help="comma separated shot ids, e.g. s01,s02")
    ap.add_argument("--profile", default="3")
    ap.add_argument("--attention", default="sdpa")
    args = ap.parse_args()

    plan = json.loads((WORK / "plan.json").read_text(encoding="utf-8"))
    shots = plan["shots"]
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    if only:
        shots = [s for s in shots if s["id"] in only]

    SHOTS.mkdir(parents=True, exist_ok=True)
    log_path = WORK / "render_log.jsonl"

    pending = [s for s in shots if not ((SHOTS / f"{s['id']}.mp4").exists() and (SHOTS / f"{s['id']}.mp4").stat().st_size > 100_000)]
    if not pending:
        log(f"all {len(shots)} requested shots already rendered, nothing to do")
        return 0

    from shared.api import init

    log(f"init WanGP session ({len(pending)}/{len(shots)} shots pending)")
    session = init(
        root=WANGP,
        output_dir=SHOTS,
        cli_args=["--attention", args.attention, "--profile", str(args.profile)],
    )
    session.ensure_ready()

    ok, failed = 0, []
    for idx, shot in enumerate(shots, 1):
        sid = shot["id"]
        dst = SHOTS / f"{sid}.mp4"
        if dst.exists() and dst.stat().st_size > 100_000:
            log(f"{idx}/{len(shots)} {sid}: already rendered, skip")
            ok += 1
            continue

        settings = dict(session.get_default_settings("ti2v_2_2"))
        prompt = shot.get("motion") or shot["prompt"]
        frames = int(args.frames or shot.get("frames") or plan.get("shot_frames") or 121)
        settings.update(
            {
                "model_type": "ti2v_2_2",
                "prompt": f"{prompt}. {plan.get('base_style', '')}".strip(),
                "negative_prompt": plan.get(
                    "negative_prompt",
                    "text, letters, watermark, logo, caption, subtitles, blurry, deformed hands, extra fingers, cartoon",
                ),
                "resolution": plan.get("resolution", "1280x704"),
                "video_length": frames,
                "num_inference_steps": args.steps,
                "guidance_scale": plan.get("guidance_scale", 5),
                "flow_shift": plan.get("flow_shift", 5),
                "force_fps": plan.get("fps", 24),
                "seed": int(shot.get("seed") or (int(plan.get("seed_offset", 0)) + 1000 + int(sid.lstrip("s")) * 37)),
            }
        )
        if shot.get("keyframe"):
            keyframe = Path(shot["keyframe"])
            if not keyframe.is_absolute():
                keyframe = WORK / keyframe
            if not keyframe.is_file():
                failed.append(sid)
                log(f"{sid}: keyframe missing: {keyframe}")
                continue
            settings["image_start"] = str(keyframe)
            settings["image_prompt_type"] = "S"

        t0 = time.time()
        log(f"{idx}/{len(shots)} {sid} '{shot['title']}': submit")
        try:
            job = session.submit_task(settings)
            result = job.result()
            if not result.success:
                msgs = "; ".join(getattr(e, "message", str(e)) for e in result.errors) or "unknown error"
                raise RuntimeError(msgs)
            files = [Path(p) for p in (result.generated_files or [])]
            if not files:
                raise RuntimeError("no generated files returned")
            src = files[0]
            if Path(src).resolve() != dst.resolve():
                shutil.copy2(src, dst)
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_frames,width,height,r_frame_rate",
                 "-of", "default=nw=1", str(dst)],
                capture_output=True, text=True,
            )
            meta = dict(
                line.split("=", 1) for line in probe.stdout.strip().splitlines() if "=" in line
            )
            secs = time.time() - t0
            info = {"shot": sid, "frames": frames, "src": str(src), "dst": str(dst), "secs": round(secs, 1), "ok": True, "probe": meta}
            log(f"{sid}: done in {secs/60:.1f} min -> {dst.name} ({frames}f) {meta}")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            secs = time.time() - t0
            info = {"shot": sid, "ok": False, "secs": round(secs, 1), "error": repr(exc)}
            log(f"{sid}: FAILED after {secs/60:.1f} min: {exc!r}")
            traceback.print_exc()
            failed.append(sid)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(info, ensure_ascii=False) + "\n")

    log(f"finished: ok={ok} failed={failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
