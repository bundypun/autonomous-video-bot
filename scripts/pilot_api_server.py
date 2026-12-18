#!/usr/bin/env python3
"""Local HTTP API for the WanGP + Kokoro pilot pipeline.

Lets another PC on the same trusted network drive this machine: submit a plan,
synthesize voices, render shots on a guarded shared GPU, assemble the film, and
download the result. All inference stays local; nothing is sent to a cloud.

Security / ops
- Every endpoint except /health requires `X-API-Key: <token>` (or Bearer).
- Token comes from PILOT_API_TOKEN or --token. There is no default.
- Binds to 127.0.0.1 unless you pass --host 0.0.0.0 (do that only on a trusted LAN).
- GPU work is serialized and goes through scripts/gpu_guard.sh; other users'
  jobs are never killed. `wait_for_gpu` (default) polls until the thresholds fit.
- File paths are confined to output/; plan shot ids are restricted to a safe charset.

Run (WanGP venv already has fastapi/uvicorn):
  cd /home/yuekun/autonomous-video-bot
  PILOT_API_TOKEN='<long-random-token>' \
    backends/WanGP/env_venv/bin/python scripts/pilot_api_server.py \
      --host 0.0.0.0 --port 8787

Then from the other PC see docs/PILOT_API.md or scripts/pilot_api_client.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = (ROOT / "output").resolve()
DEFAULT_WORK = "wangp_pilot_photo_01"
JOBS_DIR = ROOT / "output/api_jobs"
LOGS_DIR = JOBS_DIR / "logs"

GPU_GUARD = ROOT / "scripts/gpu_guard.sh"
RENDER_SCRIPT = ROOT / "scripts/wangp_pilot_render.py"
TTS_SCRIPT = ROOT / "scripts/wangp_pilot_tts.py"
ASSEMBLE_SCRIPT = ROOT / "scripts/wangp_pilot_assemble.py"
WANGP_PY = ROOT / "backends/WanGP/env_venv/bin/python"   # fastapi + torch
VENV_PY = ROOT / ".venv/bin/python"                       # numpy + sherpa-onnx

WORK_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SHOT_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

app = FastAPI(title="local-video-pilot-api", version="1.1.0")
_state: dict[str, Any] = {"token": None, "jobs": {}}
_lock = threading.Lock()
_gpu_lock = threading.Lock()   # one GPU render at a time, whatever the client sends


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def _save_job(job: dict[str, Any]) -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _job_path(job["id"]).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(_job_path(job["id"]))


def _load_jobs() -> dict[str, dict[str, Any]]:
    jobs: dict[str, dict[str, Any]] = {}
    if JOBS_DIR.exists():
        for p in sorted(JOBS_DIR.glob("*.json")):
            try:
                job = json.loads(p.read_text(encoding="utf-8"))
                if job.get("status") == "running":
                    job["status"] = "interrupted"   # server restarted mid-job
                jobs[p.stem] = job
            except Exception:
                continue
    return jobs


def _auth(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    token = _state["token"]
    if not token:
        raise HTTPException(status_code=503, detail="server token not configured")
    supplied = x_api_key
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not supplied or not secrets.compare_digest(supplied, token):
        raise HTTPException(status_code=401, detail="invalid or missing API key")


def _work_dir(name: str | None) -> Path:
    name = (name or DEFAULT_WORK).strip()
    if not WORK_RE.match(name) or name in {"api_jobs", "pilot_test"}:
        raise HTTPException(status_code=400, detail="work_dir must be a simple folder name under output/")
    path = (OUTPUT / name).resolve()
    if path.parent != OUTPUT:
        raise HTTPException(status_code=400, detail="work_dir outside output/")
    return path


def _require_plan(work: Path) -> dict[str, Any]:
    plan_path = work / "plan.json"
    if not plan_path.is_file():
        raise HTTPException(status_code=400, detail=f"plan.json not found in {work.name}; POST /plan first")
    try:
        return json.loads(plan_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"plan.json is not valid JSON: {exc}")


def _validate_plan(plan: dict[str, Any]) -> None:
    if not isinstance(plan, dict):
        raise HTTPException(status_code=422, detail="plan must be a JSON object")
    shots = plan.get("shots")
    if not isinstance(shots, list) or not (1 <= len(shots) <= 200):
        raise HTTPException(status_code=422, detail="plan.shots must be a list of 1..200 shots")
    seen = set()
    for shot in shots:
        if not isinstance(shot, dict) or not SHOT_RE.match(str(shot.get("id", ""))):
            raise HTTPException(status_code=422, detail="every shot needs an id of [A-Za-z0-9_-], max 32 chars")
        if shot["id"] in seen:
            raise HTTPException(status_code=422, detail=f"duplicate shot id {shot['id']}")
        seen.add(shot["id"])
        if not str(shot.get("prompt", "")).strip():
            raise HTTPException(status_code=422, detail=f"shot {shot['id']} has no prompt")
    cast = plan.get("cast")
    if not isinstance(cast, list) or not cast:
        raise HTTPException(status_code=422, detail="plan.cast must be a non-empty list")
    if not isinstance(plan.get("cards"), dict):
        raise HTTPException(status_code=422, detail="plan.cards must be an object")


def _gpu_stats(gpu: int) -> tuple[int, int]:
    out = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15,
    )
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or "nvidia-smi failed")
    free, util = [int(x.strip()) for x in out.stdout.strip().split(",")[:2]]
    return free, util


def _wait_for_gpu(gpu: int, min_free: int, max_util: int, timeout_s: int,
                  stop: threading.Event) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        if stop.is_set():
            raise RuntimeError("cancelled while waiting for GPU")
        free, util = _gpu_stats(gpu)
        if free >= min_free and util <= max_util:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"GPU {gpu} not free after {timeout_s}s (free={free}MiB util={util}%; "
                f"need free>={min_free} util<={max_util})"
            )
        stop.wait(60)


def _run_stage(job_id: str, name: str, cmd: list[str], cwd: Path,
               env: dict[str, str], log, stop: threading.Event) -> int:
    merged = os.environ.copy()
    merged.update(env)
    log.write(f"[{_now()}] {name}: $ {' '.join(cmd)}\n")
    log.flush()
    with _lock:
        job = _state["jobs"][job_id]
        job["stage"] = name
        _save_job(job)
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT,
                            env=merged, start_new_session=True)
    with _lock:
        job = _state["jobs"][job_id]
        job["pid"] = proc.pid
        _save_job(job)
    while proc.poll() is None:
        if stop.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            return 130
        stop.wait(2)
    return proc.returncode


def _run_job(job_id: str, stages: list[dict[str, Any]], cwd: Path,
             stop: threading.Event) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{job_id}.log"
    with _lock:
        job = _state["jobs"][job_id]
        job.update({"status": "running", "started_at": _now(), "log": str(log_path)})
        _save_job(job)

    rc = 0
    try:
        with log_path.open("a", encoding="utf-8") as log:
            for stage in stages:
                if stage.get("wait_for_gpu"):
                    gpu = int(stage["gpu"])
                    log.write(f"[{_now()}] waiting for GPU {gpu} "
                              f"(free>={stage['min_free_mib']}MiB, util<={stage['max_util']}%)\n")
                    log.flush()
                    _wait_for_gpu(gpu, int(stage["min_free_mib"]), int(stage["max_util"]),
                                  int(stage["wait_timeout_s"]), stop)
                rc = _run_stage(job_id, stage["name"], stage["cmd"], cwd,
                                stage.get("env", {}), log, stop)
                if rc != 0:
                    break
    except Exception as exc:  # surface setup errors in the job, not as a dead thread
        rc = 1
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"[{_now()}] error: {exc}\n")

    with _lock:
        job = _state["jobs"][job_id]
        job.update({
            "status": "succeeded" if rc == 0 else ("cancelled" if rc == 130 else "failed"),
            "return_code": rc,
            "finished_at": _now(),
        })
        job.pop("pid", None)
        _save_job(job)


def _submit(kind: str, stages: list[dict[str, Any]], cwd: Path,
            meta: dict[str, Any]) -> dict[str, Any]:
    job_id = f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    job = {
        "id": job_id,
        "kind": kind,
        "status": "queued",
        "created_at": _now(),
        "meta": meta,
        "stages": [s["name"] for s in stages],
        "cancel_requested": False,
    }
    with _lock:
        _state["jobs"][job_id] = job
        _save_job(job)
    stop = threading.Event()
    _state.setdefault("stops", {})[job_id] = stop

    def runner() -> None:
        needs_gpu = any(s.get("gpu") is not None or s.get("wait_for_gpu") for s in stages)
        if needs_gpu:
            with _gpu_lock:
                _run_job(job_id, stages, cwd, stop)
        else:
            _run_job(job_id, stages, cwd, stop)

    threading.Thread(target=runner, daemon=True).start()
    return job


def _render_stages(payload: dict[str, Any], work: Path) -> list[dict[str, Any]]:
    steps = int(payload.get("steps", 30))
    only = str(payload.get("only", "")).strip()
    if only and not all(SHOT_RE.match(s.strip()) for s in only.split(",") if s.strip()):
        raise HTTPException(status_code=422, detail="only must be comma-separated shot ids")
    gpu = int(payload.get("gpu", 1))
    min_free = int(payload.get("min_free_mib", 28000))
    max_util = int(payload.get("max_util", 100))
    wait_timeout = int(payload.get("wait_timeout_s", 6 * 3600))
    wait = bool(payload.get("wait_for_gpu", True))
    if steps < 1 or steps > 200:
        raise HTTPException(status_code=422, detail="steps must be 1..200")
    if gpu < 0 or gpu > 15:
        raise HTTPException(status_code=422, detail="gpu index looks wrong")

    render_cmd = [str(WANGP_PY), str(RENDER_SCRIPT), "--steps", str(steps),
                  "--profile", str(payload.get("profile", "3")),
                  "--attention", str(payload.get("attention", "sdpa"))]
    if only:
        render_cmd += ["--only", only]
    guard_cmd = [str(GPU_GUARD), str(gpu), str(min_free), str(max_util),
                 "--", "env", f"WAN_GPU={gpu}"] + render_cmd
    return [{
        "name": "render",
        "cmd": guard_cmd,
        "env": {"PILOT_WORK": str(work), "WAN_GPU": str(gpu)},
        "gpu": gpu,
        "wait_for_gpu": wait,
        "min_free_mib": min_free,
        "max_util": max_util,
        "wait_timeout_s": wait_timeout,
    }]


def _cpu_stages(work: Path, include_tts: bool, include_assemble: bool) -> list[dict[str, Any]]:
    stages = []
    if include_tts:
        stages.append({"name": "tts", "cmd": [str(VENV_PY), str(TTS_SCRIPT)],
                       "env": {"PILOT_WORK": str(work)}})
    if include_assemble:
        stages.append({"name": "assemble", "cmd": [str(VENV_PY), str(ASSEMBLE_SCRIPT)],
                       "env": {"PILOT_WORK": str(work)}})
    return stages


@app.on_event("startup")
def _startup() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        _state["jobs"].update(_load_jobs())


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "time": _now(), "version": app.version}


@app.get("/models")
def models(_: None = Depends(_auth)) -> dict[str, Any]:
    def files(base: Path, patterns: list[str]) -> list[dict[str, Any]]:
        out = []
        for pat in patterns:
            for p in base.glob(pat):
                if p.is_file():
                    out.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size})
        return sorted(out, key=lambda x: x["bytes"], reverse=True)

    return {
        "video_ckpts": files(ROOT / "backends/WanGP/ckpts", ["*.safetensors", "umt5-xxl/*.safetensors"]),
        "tts": files(ROOT / "backends/sherpa-tts", ["*/model.onnx", "*/voices.bin"]),
        "piper": files(ROOT / "backends/piper-voices", ["*.onnx"]),
    }


@app.get("/jobs")
def list_jobs(_: None = Depends(_auth), limit: int = Query(default=50, ge=1, le=500)
              ) -> list[dict[str, Any]]:
    with _lock:
        jobs = sorted(_state["jobs"].values(), key=lambda j: j.get("created_at", ""), reverse=True)
    return jobs[:limit]


@app.get("/jobs/{job_id}")
def get_job(job_id: str, _: None = Depends(_auth)) -> dict[str, Any]:
    with _lock:
        job = _state["jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@app.get("/jobs/{job_id}/log", response_class=PlainTextResponse)
def get_job_log(job_id: str, _: None = Depends(_auth), tail: int = Query(default=200, ge=1, le=5000)
                ) -> str:
    with _lock:
        job = _state["jobs"].get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    path = Path(job.get("log") or LOGS_DIR / f"{job_id}.log")
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-tail:]) + ("\n" if lines else "")


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, _: None = Depends(_auth)) -> dict[str, Any]:
    with _lock:
        job = _state["jobs"].get(job_id)
        stop = _state.get("stops", {}).get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    if job["status"] in {"succeeded", "failed", "cancelled", "interrupted"}:
        return {"job": job, "note": "already finished"}
    stop = stop or _state.setdefault("stops", {}).setdefault(job_id, threading.Event())
    stop.set()
    with _lock:
        job["cancel_requested"] = True
        _save_job(job)
    return {"job": job, "note": "cancel requested"}


@app.post("/plan")
def put_plan(payload: dict[str, Any], _: None = Depends(_auth)) -> dict[str, Any]:
    """Create or replace output/<work_dir>/plan.json (the video definition)."""
    work = _work_dir(payload.get("work_dir"))
    plan = payload.get("plan")
    _validate_plan(plan)
    work.mkdir(parents=True, exist_ok=True)
    target = work / "plan.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(target)
    return {"ok": True, "work_dir": work.name, "path": str(target.relative_to(ROOT)),
            "shots": len(plan["shots"])}


@app.get("/work")
def work_status(_: None = Depends(_auth), work_dir: str = Query(default=DEFAULT_WORK)
                ) -> dict[str, Any]:
    work = _work_dir(work_dir)
    shots = []
    shots_dir = work / "shots"
    if shots_dir.is_dir():
        for p in sorted(shots_dir.glob("s*.mp4")):
            if not SHOT_RE.match(p.stem):
                continue
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
                 "-of", "json", str(p)],
                capture_output=True, text=True,
            )
            info: dict[str, Any] = {"file": p.name, "bytes": p.stat().st_size}
            try:
                stream = json.loads(probe.stdout)["streams"][0]
                info.update(stream)
            except Exception:
                info["probe"] = "failed"
            shots.append(info)
    voice = work / "voice/manifest.json"
    film = work / "FILM_pilot_zh.mp4"
    return {
        "work_dir": work.name,
        "plan": (work / "plan.json").is_file(),
        "shots": shots,
        "voice_manifest": voice.is_file(),
        "film": {"path": str(film.relative_to(ROOT)), "bytes": film.stat().st_size}
                 if film.is_file() else None,
    }


@app.post("/tts")
def tts(payload: dict[str, Any], _: None = Depends(_auth)) -> dict[str, Any]:
    work = _work_dir(payload.get("work_dir"))
    _require_plan(work)
    return _submit("tts", _cpu_stages(work, True, False), ROOT, {"work_dir": work.name})


@app.post("/render")
def render(payload: dict[str, Any], _: None = Depends(_auth)) -> dict[str, Any]:
    work = _work_dir(payload.get("work_dir"))
    _require_plan(work)
    stages = _render_stages(payload, work)
    return _submit("render", stages, ROOT, {
        "work_dir": work.name, "steps": int(payload.get("steps", 30)),
        "only": str(payload.get("only", "")), "gpu": int(payload.get("gpu", 1)),
    })


@app.post("/assemble")
def assemble(payload: dict[str, Any], _: None = Depends(_auth)) -> dict[str, Any]:
    work = _work_dir(payload.get("work_dir"))
    _require_plan(work)
    return _submit("assemble", _cpu_stages(work, False, True), ROOT, {"work_dir": work.name})


@app.post("/pipeline")
def pipeline(payload: dict[str, Any], _: None = Depends(_auth)) -> dict[str, Any]:
    """tts -> render -> assemble in one job (GPU stage waits behind the guard)."""
    work = _work_dir(payload.get("work_dir"))
    _require_plan(work)
    stages = _cpu_stages(work, True, False) + _render_stages(payload, work) \
        + _cpu_stages(work, False, True)
    return _submit("pipeline", stages, ROOT, {
        "work_dir": work.name, "steps": int(payload.get("steps", 30)),
        "only": str(payload.get("only", "")), "gpu": int(payload.get("gpu", 1)),
    })


@app.get("/file")
def get_file(_: None = Depends(_auth), path: str = Query(..., min_length=1)) -> FileResponse:
    """Download a file under output/, e.g. path=wangp_pilot_photo_01/FILM_pilot_zh.mp4."""
    target = (OUTPUT / path).resolve()
    if target != OUTPUT and OUTPUT not in target.parents:
        raise HTTPException(status_code=400, detail="path outside output/")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(str(target), filename=target.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--token", default=os.environ.get("PILOT_API_TOKEN"))
    args = ap.parse_args()
    if not args.token or len(args.token) < 12:
        raise SystemExit("set PILOT_API_TOKEN (>=12 chars) or pass --token; there is no default token")
    _state["token"] = args.token
    _state["stops"] = {}
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
