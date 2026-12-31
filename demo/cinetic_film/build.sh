#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CINETIC_SCRIPTS="/home/dell/.agents/skills/cinetic-studio/scripts"
PW_PYTHON="/usr/bin/python"
AUDIO_PYTHON="/home/dell/Projects/human-bci-bench/.venv/bin/python"
OUT_MP4="/home/dell/Projects/morph-hrr/demo/morph_hrr_viral_demo.mp4"

SILENT_MP4="$DIR/silent.mp4"
RAW_WAV="$DIR/score.wav"
NORM_WAV="$DIR/score_norm.wav"
PACE_JSON="$DIR/pace.json"
REVIEW_DIR="$DIR/review_proof"

rm -f "$SILENT_MP4" "$RAW_WAV" "$NORM_WAV" "$PACE_JSON"
rm -rf "$REVIEW_DIR"

echo "=== [1/5] Rendering 1920x1080 @ 60fps (1800 frames / 30.0s, 2x shutter) ==="
"$PW_PYTHON" "$CINETIC_SCRIPTS/canvas_movie.py" "$DIR/film.html" \
  --movie "$SILENT_MP4" --samples 2 --shutter 0.42 --threads 6

echo "=== [2/5] Synthesizing 48 kHz 3-layer stereo score + frame-locked foley ==="
"$AUDIO_PYTHON" "$DIR/score.py" --out "$RAW_WAV"

echo "=== [3/5] Two-pass EBU R128 loudnorm (-14.5 LUFS, -1.5 dBTP) ==="
LN_STATS="$(ffmpeg -nostdin -hide_banner -i "$RAW_WAV" \
  -af "loudnorm=I=-14.5:TP=-1.5:LRA=7:print_format=json" \
  -f null - 2>&1 | sed -n '/^{/,/^}/p')"

read -r MEAS_I MEAS_TP MEAS_LRA MEAS_THRESH OFFSET <<<"$("$PW_PYTHON" -c "
import json, sys
d = json.loads(sys.stdin.read())
print(d['input_i'], d['input_tp'], d['input_lra'], d['input_thresh'], d['target_offset'])
" <<<"$LN_STATS")"

ffmpeg -nostdin -y -v error -i "$RAW_WAV" \
  -af "loudnorm=I=-14.5:TP=-1.5:LRA=7:measured_I=${MEAS_I}:measured_TP=${MEAS_TP}:measured_LRA=${MEAS_LRA}:measured_thresh=${MEAS_THRESH}:offset=${OFFSET}:linear=true:print_format=summary" \
  -ar 48000 -ac 2 -c:a pcm_s24le "$NORM_WAV"

echo "=== [4/5] Muxing Rec.709 H.264 + 48 kHz stereo AAC -> $OUT_MP4 ==="
ffmpeg -nostdin -y -v error -i "$SILENT_MP4" -i "$NORM_WAV" \
  -map 0:v:0 -map 1:a:0 \
  -c:v copy \
  -c:a aac -b:a 192k -ar 48000 -ac 2 \
  -movflags +faststart -shortest \
  "$OUT_MP4"

echo "=== [5/5] Running Cinetic tempo.py & review.py --web ==="
"$PW_PYTHON" "$CINETIC_SCRIPTS/tempo.py" "$OUT_MP4" --out "$PACE_JSON" --tail 1.5
"$PW_PYTHON" "$CINETIC_SCRIPTS/review.py" "$OUT_MP4" --web --size 1920x1080 --fps 60 \
  --out "$REVIEW_DIR" --at 2.6 8.2 14.8 19.6 22.8 26.0 29.0

echo "Done: $OUT_MP4"
