#!/usr/bin/env python3
"""Render cinematic keyframes for a story with Flux.2 Klein 4B, locally.

Reads output/<work>/keyframes.json:
{
  "resolution": "1280x704",
  "steps": 4,
  "guidance_scale": 1,
  "style": "cinematic 35mm ... no text, no watermark",
  "frames": [
    {"id": "k01", "prompt": "wide shot ...", "seed": 101},
    ...
  ]
}

Writes output/<work>/keyframes/k01.jpg (resumable). Then the I2V renderer
(scripts/wangp_pilot_render.py) animates each keyframe.

Run through scripts/gpu_guard.sh so a shared GPU is never taken by force:

  scripts/gpu_guard.sh 0 28000 100 -- env PILOT_WORK=$PWD/output/<work> \
    backends/WanGP/env_venv/bin/python scripts/wangp_keyframe_render.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WANGP = ROOT / "backends/WanGP"
WORK = Path(os.environ.get("PILOT_WORK", ROOT / "output/wangp_pilot_photo_01"))
KEYFRAMES = WORK / "keyframes"

sys.path.insert(0, str(WANGP))


def log(msg: str) -> None:
    print(f"[keyframe] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0, help="override keyframes.json steps")
    ap.add_argument("--only", default="", help="comma separated frame ids, e.g. k01,k02")
    ap.add_argument("--profile", default="3")
    ap.add_argument("--attention", default="sdpa")
    args = ap.parse_args()

    spec = json.loads((WORK / "keyframes.json").read_text(encoding="utf-8"))
    frames = spec["frames"]
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    if only:
        frames = [f for f in frames if f["id"] in only]

    KEYFRAMES.mkdir(parents=True, exist_ok=True)
    pending = [
        f for f in frames
        if not ((KEYFRAMES / f"{f['id']}.jpg").exists() and (KEYFRAMES / f"{f['id']}.jpg").stat().st_size > 20_000)
    ]
    if not pending:
        log(f"all {len(frames)} requested keyframes already rendered")
        return 0

    from shared.api import init

    log(f"init WanGP session ({len(pending)}/{len(frames)} keyframes pending)")
    session = init(
        root=WANGP,
        output_dir=KEYFRAMES,
        cli_args=["--attention", args.attention, "--profile", str(args.profile)],
    )
    session.ensure_ready()

    steps = args.steps or int(spec.get("steps", 4))
    style = str(spec.get("style", "")).strip()
    ok, failed = 0, []

    for idx, frame in enumerate(frames, 1):
        fid = frame["id"]
        dst = KEYFRAMES / f"{fid}.jpg"
        if dst.exists() and dst.stat().st_size > 20_000:
            log(f"{idx}/{len(frames)} {fid}: exists, skip")
            ok += 1
            continue

        settings = dict(session.get_default_settings("flux2_klein_4b"))
        prompt = frame["prompt"]
        if style:
            prompt = f"{prompt}. {style}"
        settings.update({
            "model_type": "flux2_klein_4b",
            "prompt": prompt,
            "negative_prompt": spec.get(
                "negative_prompt",
                "text, letters, watermark, logo, caption, subtitles, blurry, deformed hands, "
                "extra fingers, cartoon, anime, CGI, 3D render, plastic skin, waxy face, "
                "airbrushed skin, beauty filter, uncanny, distorted faces, frozen mannequin, "
                "stiff pose, lifeless expression, dead eyes",
            ),
            "resolution": spec.get("resolution", "1280x704"),
            "num_inference_steps": steps,
            "guidance_scale": spec.get("guidance_scale", 1),
            "seed": int(frame.get("seed", 42)),
            "batch_size": 1,
            "image_mode": 1,
        })
        if frame.get("ref_image"):
            ref = Path(frame["ref_image"])
            if not ref.is_absolute():
                ref = WORK / ref
            if not ref.is_file():
                log(f"{fid}: reference image missing: {ref}")
                failed.append(fid)
                continue
            settings["image_start"] = str(ref)
            settings["image_prompt_type"] = "S"

        t0 = time.time()
        log(f"{idx}/{len(frames)} {fid}: submit")
        try:
            result = session.submit_task(settings).result()
            if not result.success:
                msgs = "; ".join(getattr(e, "message", str(e)) for e in (result.errors or [])) or "unknown error"
                raise RuntimeError(msgs)
            files = [Path(p) for p in (result.generated_files or [])]
            if not files:
                raise RuntimeError("no generated files returned")
            if files[0].resolve() != dst.resolve():
                shutil.copy2(files[0], dst)
            secs = time.time() - t0
            log(f"{fid}: done in {secs:.0f}s -> {dst.name}")
            ok += 1
        except Exception as exc:
            log(f"{fid}: FAILED: {exc}")
            failed.append(fid)

    log(f"finished: ok={ok} failed={failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
