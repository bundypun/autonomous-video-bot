#!/usr/bin/env bash
# Assemble the seven 45 s devotional shorts (captions, cards, music, loudness).
# Shots must already exist. CPU only; safe to run while a different GPU job runs.
set -u
cd "$(dirname "$0")/.."

if [ "$#" -gt 0 ]; then
  WORKS=("$@")
else
  WORKS=(
    faith_01_envy
    faith_02_love
    faith_03_obey
    faith_04_share
    faith_05_important
    faith_06_righteous
    faith_07_age
  )
fi

for w in "${WORKS[@]}"; do
  echo "== $w assemble $(date '+%F %T')"
  if [ ! -f "output/$w/voice/manifest.json" ]; then
    echo "== $w missing voice manifest, skip"
    continue
  fi
  expected=$(.venv/bin/python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["shots"]))' "output/$w/plan.json" 2>/dev/null || echo 8)
  if [ "$(find "output/$w/shots" -maxdepth 1 -name 's??.mp4' 2>/dev/null | wc -l)" -lt "$expected" ]; then
    echo "== $w missing shots, skip"
    continue
  fi
  env PILOT_WORK="$PWD/output/$w" \
    .venv/bin/python scripts/wangp_pilot_assemble.py \
    > "output/$w/assemble.log" 2>&1
  rc=$?
  tail -n 4 "output/$w/assemble.log"
  echo "== $w assemble rc=$rc"
done
