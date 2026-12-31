#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_MP4="/home/dell/Projects/morph-hrr/demo/morph_hrr_viral_demo.mp4"
SCRIPTS="/home/dell/.agents/skills/cinetic-studio/scripts"
PY_PLAY="/usr/bin/python"
PY_NUM="/home/dell/Projects/human-bci-bench/.venv/bin/python"

cd "$DIR"

echo "==> [1/5] Generating 105.0s (1:45) stereo score..."
"$PY_NUM" score.py

echo "==> [2/5] Normalizing audio (-14.5 LUFS, -1.5 dBTP)..."
ffmpeg -y -i score.wav \
  -af "loudnorm=I=-14.5:TP=-1.5:LRA=9:linear=true" \
  -ar 48000 -ac 2 score_norm.wav

echo "==> [3/5] Rendering 6,300 frames (105.0s @ 60fps, 1920x1080, 2x shutter)..."
rm -f silent.mp4
"$PY_PLAY" "$SCRIPTS/canvas_movie.py" \
  film.html --movie silent.mp4 \
  --samples 2 --shutter 0.38 --threads 7

echo "==> [4/5] Muxing Rec.709 H.264 + AAC 192k + faststart..."
ffmpeg -y -i silent.mp4 -i score_norm.wav \
  -map 0:v:0 -map 1:a:0 \
  -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:a aac -b:a 192k -ar 48000 -ac 2 \
  -movflags +faststart \
  -shortest "$OUT_MP4"

echo "==> [5/5] Running tempo.py & review.py --web..."
"$PY_PLAY" "$SCRIPTS/tempo.py" "$OUT_MP4" --tail 2.5 --out pace.json || true
"$PY_PLAY" "$SCRIPTS/review.py" "$OUT_MP4" --web --out review_proof \
  --at 3.0 8.5 13.5 23.0 29.5 36.0 42.0 47.5 56.5 60.5 72.0 81.5 93.5 103.0

echo "==> Done! Output: $OUT_MP4"
ls -lh "$OUT_MP4"
