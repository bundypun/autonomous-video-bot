#!/usr/bin/env python3
"""Tiny client for pilot_api_server.py — works on any PC with Python 3.9+.

No third-party packages; only the standard library. Use it from the other
machine on the same network.

  set PILOT_API_TOKEN=...            (Windows)   /  export PILOT_API_TOKEN=...
  python pilot_api_client.py --server http://158.132.154.210:8799 health
  python pilot_api_client.py --plan plan.json plan --work my_film
  python pilot_api_client.py pipeline --work my_film --steps 30 --wait
  python pilot_api_client.py download --path my_film/FILM_pilot_zh.mp4 --out FILM.mp4

Commands: health, models, plan, work, tts, render, assemble, pipeline,
          jobs, job, log, cancel, wait, download.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_SERVER = os.environ.get("PILOT_API_SERVER", "http://127.0.0.1:8799")


def call(server: str, token: str, method: str, path: str,
         body: dict | None = None, raw: bool = False, out: Path | None = None):
    url = server.rstrip("/") + path
    data = None
    headers = {"X-API-Key": token}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open("wb") as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                return {"saved": str(out), "bytes": out.stat().st_size}
            payload = resp.read()
            if raw:
                text = payload.decode("utf-8", "replace")
                return text
            return json.loads(payload.decode("utf-8")) if payload else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {exc.code} {url}\n{detail}")
    except urllib.error.URLError as exc:
        raise SystemExit(f"cannot reach {url}: {exc.reason}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Client for the local video pilot API")
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--token", default=os.environ.get("PILOT_API_TOKEN"))
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health")
    sub.add_parser("models")

    p = sub.add_parser("plan", help="upload/replace plan.json for a work dir")
    p.add_argument("--work", default="wangp_pilot_photo_01")
    p.add_argument("--plan", required=True, help="local plan.json to upload")

    p = sub.add_parser("work", help="show plan/shots/voice/film status")
    p.add_argument("--work", default="wangp_pilot_photo_01")

    for name in ("tts", "assemble"):
        p = sub.add_parser(name)
        p.add_argument("--work", default="wangp_pilot_photo_01")

    for name in ("render", "pipeline"):
        p = sub.add_parser(name)
        p.add_argument("--work", default="wangp_pilot_photo_01")
        p.add_argument("--steps", type=int, default=30)
        p.add_argument("--only", default="", help="comma-separated shot ids, e.g. s01,s02")
        p.add_argument("--gpu", type=int, default=1)
        p.add_argument("--min-free-mib", type=int, default=28000)
        p.add_argument("--max-util", type=int, default=100)
        p.add_argument("--wait-timeout-s", type=int, default=6 * 3600)
        p.add_argument("--no-wait", action="store_true", help="fail fast instead of waiting for a free GPU")

    p = sub.add_parser("jobs")
    p.add_argument("--limit", type=int, default=50)

    p = sub.add_parser("job")
    p.add_argument("job_id")

    p = sub.add_parser("log")
    p.add_argument("job_id")
    p.add_argument("--tail", type=int, default=200)

    p = sub.add_parser("cancel")
    p.add_argument("job_id")

    p = sub.add_parser("wait")
    p.add_argument("job_id")
    p.add_argument("--interval", type=int, default=10)

    p = sub.add_parser("download")
    p.add_argument("--path", required=True, help="path under output/, e.g. my_film/FILM_pilot_zh.mp4")
    p.add_argument("--out", default="")

    args = ap.parse_args()
    if not args.token:
        raise SystemExit("set PILOT_API_TOKEN or pass --token")
    srv, tok = args.server, args.token

    def show(obj):
        if args.json:
            print(json.dumps(obj, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(obj, ensure_ascii=False, indent=2))

    if args.cmd == "health":
        show(call(srv, tok, "GET", "/health"))
    elif args.cmd == "models":
        show(call(srv, tok, "GET", "/models"))
    elif args.cmd == "plan":
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        show(call(srv, tok, "POST", "/plan", {"work_dir": args.work, "plan": plan}))
    elif args.cmd == "work":
        q = urllib.parse.urlencode({"work_dir": args.work})
        show(call(srv, tok, "GET", f"/work?{q}"))
    elif args.cmd in ("tts", "assemble"):
        show(call(srv, tok, "POST", f"/{args.cmd}", {"work_dir": args.work}))
    elif args.cmd in ("render", "pipeline"):
        body = {
            "work_dir": args.work, "steps": args.steps, "only": args.only,
            "gpu": args.gpu, "min_free_mib": args.min_free_mib,
            "max_util": args.max_util, "wait_timeout_s": args.wait_timeout_s,
            "wait_for_gpu": not args.no_wait,
        }
        show(call(srv, tok, "POST", f"/{args.cmd}", body))
    elif args.cmd == "jobs":
        q = urllib.parse.urlencode({"limit": args.limit})
        show(call(srv, tok, "GET", f"/jobs?{q}"))
    elif args.cmd == "job":
        show(call(srv, tok, "GET", f"/jobs/{args.job_id}"))
    elif args.cmd == "log":
        q = urllib.parse.urlencode({"tail": args.tail})
        sys.stdout.write(call(srv, tok, "GET", f"/jobs/{args.job_id}/log?{q}", raw=True))
    elif args.cmd == "cancel":
        show(call(srv, tok, "POST", f"/jobs/{args.job_id}/cancel"))
    elif args.cmd == "wait":
        while True:
            job = call(srv, tok, "GET", f"/jobs/{args.job_id}")
            status = job.get("status")
            print(f"[{time.strftime('%H:%M:%S')}] {args.job_id} {status} stage={job.get('stage', '-')}",
                  flush=True)
            if status in {"succeeded", "failed", "cancelled", "interrupted"}:
                show(job)
                raise SystemExit(0 if status == "succeeded" else 1)
            time.sleep(args.interval)
    elif args.cmd == "download":
        q = urllib.parse.urlencode({"path": args.path})
        out = Path(args.out) if args.out else Path(args.path).name
        show(call(srv, tok, "GET", f"/file?{q}", out=out))


if __name__ == "__main__":
    main()
