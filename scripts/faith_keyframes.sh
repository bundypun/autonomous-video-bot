#!/usr/bin/env bash
# Render Flux.2 Klein keyframes for the seven 45 s devotional shorts.
# Resumable: existing keyframes are skipped by wangp_keyframe_render.py.
# Must run through gpu_guard.sh; GPU 1 is never touched.
set -u
cd "$(dirname "$0")/.."

WORKS=(
  faith_01_envy
  faith_03_obey
  faith_04_share
  faith_05_important
  faith_06_righteous
  faith_07_age
)

for w in "${WORKS[@]}"; do
  log="output/$w/keyframes.log"
  echo "== $w keyframes $(date '+%F %T')"
  expected=$(.venv/bin/python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["frames"]))' "output/$w/keyframes.json" 2>/dev/null || echo 8)
  if [ -d "output/$w/keyframes" ] && [ "$(find "output/$w/keyframes" -name 'k*.jpg' | wc -l)" -ge "$expected" ]; then
    echo "== $w already has $expected keyframes, skip"
    continue
  fi
  env PILOT_WORK="$PWD/output/$w" \
    scripts/gpu_guard.sh 0 28000 100 -- \
    env PILOT_WORK="$PWD/output/$w" PYTHONPATH="$PWD/backends/WanGP" \
    backends/WanGP/env_venv/bin/python scripts/wangp_keyframe_render.py \
    > "$log" 2>&1
  rc=$?
  tail -n 4 "$log"
  echo "== $w keyframes rc=$rc"
done
