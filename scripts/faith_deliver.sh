#!/usr/bin/env bash
# Copy the seven finished films to the Desktop with clear Chinese names and zip them.
# Reads only finished FILM_pilot_zh.mp4 files; skips missing ones.
set -u
cd "$(dirname "$0")/.."

DEST="/home/yuekun/Desktop/每日靈修_7部_45s"
mkdir -p "$DEST"

copy_one() {
  local work="$1" out="$2"
  local src="output/$work/FILM_pilot_zh.mp4"
  if [ ! -f "$src" ]; then
    echo "skip $work (no film yet)"
    return 1
  fi
  cp -f "$src" "$DEST/$out"
  echo "copied $out"
}

copy_one faith_01_envy          "01_嫉妒心_45s.mp4"
copy_one faith_02_love          "02_愛的考驗_45s.mp4"
copy_one faith_03_obey          "03_聽道行道_45s.mp4"
copy_one faith_04_share         "04_分享之樂_45s.mp4"
copy_one faith_05_important     "05_重要的事_45s.mp4"
copy_one faith_06_righteous     "06_沒有義人_45s.mp4"
copy_one faith_07_age           "07_愚蠢與蒼老_45s.mp4"

if [ -f "$DEST/01_嫉妒心_45s.mp4" ]; then
  cat > "$DEST/觀看順序.txt" <<'TXT'
每日靈修小品 · 七部 45 秒短片
================================
01 嫉妒心      雅各書 3:16
02 愛的考驗    哥林多前書 13:4,8
03 聽道行道    雅各書 1:22
04 分享之樂    彼得前書 3:8
05 重要的事    馬太福音 6:25
06 沒有義人    約翰福音 3:19
07 愚蠢與蒼老  傳道書 12:1

全部本地生成：Flux.2 Klein 關鍵幀 + Wan2.2 TI2V-5B 動畫 +
Kokoro-82M 國語旁白 + ffmpeg 合成。無雲端、無浮水印、無真人臉。
TXT
fi

if command -v zip >/dev/null 2>&1; then
  rm -f "$DEST/每日靈修_7部_45s.zip"
  ( cd "$DEST" && zip -j -q "每日靈修_7部_45s.zip" ./*.mp4 觀看順序.txt 2>/dev/null || true )
  ls -lh "$DEST" | tail -n 12
fi
