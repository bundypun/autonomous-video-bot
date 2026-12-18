#!/usr/bin/env bash
# One-command batch: render -> assemble -> QA -> deliver the devotional shorts.
# Fully local: Wan2.2 TI2V-5B on GPU 0 (via gpu_guard.sh), ffmpeg on CPU.
# Resumable: works with existing shots are skipped; finished films are re-assembled.
#
# Usage:
#   scripts/faith_run_all.sh                      # faith_03..07
#   scripts/faith_run_all.sh faith_04_share ...   # explicit works
set -u
cd "$(dirname "$0")/.."

if [ "$#" -gt 0 ]; then
  WORKS=("$@")
else
  WORKS=(faith_03_obey faith_04_share faith_05_important faith_06_righteous faith_07_age)
fi

STAMP=$(date '+%Y%m%d_%H%M')
SUMMARY="output/BATCH_SUMMARY_${STAMP}.txt"
mkdir -p output

{
  echo "每日靈修 45s batch — $(date '+%F %T')"
  echo "works: ${WORKS[*]}"
  echo
} | tee "$SUMMARY"

# 1) Render missing shots (GPU 0 only).
scripts/faith_render_all.sh "${WORKS[@]}" 2>&1 | tee -a "$SUMMARY"

# 2) Assemble films (CPU).
scripts/faith_assemble_all.sh "${WORKS[@]}" 2>&1 | tee -a "$SUMMARY"

# 3) QA each finished film.
echo "== QA $(date '+%F %T')" | tee -a "$SUMMARY"
for w in "${WORKS[@]}"; do
  if [ -f "output/$w/FILM_pilot_zh.mp4" ]; then
    env PILOT_WORK="$PWD/output/$w" .venv/bin/python scripts/faith_qa.py \
      > "output/$w/qa.log" 2>&1
    rc=$?
    echo "-- $w qa rc=$rc" | tee -a "$SUMMARY"
    grep -E '^(duration|video|audio|Input Integrated|Input True Peak|  duration ok|  resolution ok|  fps ok)' \
      "output/$w/qa_report.txt" 2>/dev/null | tee -a "$SUMMARY"
  else
    echo "-- $w missing film, skipped" | tee -a "$SUMMARY"
  fi
done

# 4) Deliver everything that exists.
echo "== deliver $(date '+%F %T')" | tee -a "$SUMMARY"
scripts/faith_deliver.sh 2>&1 | tee -a "$SUMMARY"

echo
echo "summary: $SUMMARY"
