#!/usr/bin/env bash
# Render the remaining 45 s devotional shorts with Wan2.2 TI2V-5B.
# Resumable: existing shots/sXX.mp4 are skipped by wangp_pilot_render.py.
# Must run through gpu_guard.sh; GPU 1 is never touched.
set -u
cd "$(dirname "$0")/.."

if [ "$#" -gt 0 ]; then
  WORKS=("$@")
else
  WORKS=(
    faith_01_envy
    faith_03_obey
    faith_04_share
    faith_05_important
    faith_06_righteous
    faith_07_age
  )
fi

for w in "${WORKS[@]}"; do
  log="output/$w/render_40.log"
  echo "== $w render $(date '+%F %T')"
  expected=$(.venv/bin/python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["shots"]))' "output/$w/plan.json" 2>/dev/null || echo 8)
  have=$(find "output/$w/shots" -maxdepth 1 -name 's??.mp4' 2>/dev/null | wc -l)
  if [ "$have" -ge "$expected" ]; then
    echo "== $w already has $expected shots, skip"
    continue
  fi
  env PILOT_WORK="$PWD/output/$w" \
    scripts/gpu_guard.sh 0 28000 100 -- \
    env PILOT_WORK="$PWD/output/$w" PYTHONPATH="$PWD/backends/WanGP" \
    backends/WanGP/env_venv/bin/python scripts/wangp_pilot_render.py --steps 40 \
    > "$log" 2>&1
  rc=$?
  tail -n 6 "$log"
  echo "== $w render rc=$rc"
done
