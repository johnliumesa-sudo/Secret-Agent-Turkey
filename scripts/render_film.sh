#!/bin/bash
# Full film render, unattended: N parallel Cycles jobs, then the encode with smooth motion.
#   bash render_film.sh FILM.py OUT_FRAMES SOUNDTRACK.wav OUT.mp4 SHOTS_DIR "a,b,c" "d,e" "f,g" ...
# Each quoted shot list is one background job (3 jobs on 4 cores). Env: PY (python with bpy),
# SIZE (960x540), STEP (4), SAMPLES (8). Frames rendered every STEP'th frame are motion-interpolated
# back to 24 fps. Log: OUT_FRAMES.log ends with FILMDONE. Grep OUT_FRAMES_job*.log for FAIL.
HERE=$(cd "$(dirname "$0")" && pwd)
FILM=$1 OUT=$2 SND=$3 MP4=$4 BLENDS=$5; shift 5
PY=${PY:-python} SIZE=${SIZE:-960x540} STEP=${STEP:-4} SAMPLES=${SAMPLES:-8}
FPS=$((24 / STEP)) i=0
for list in "$@"; do
  i=$((i+1))
  "$PY" "$HERE/preview_render.py" "$FILM" "$OUT" --blends "$BLENDS" --step $STEP --size $SIZE \
        --samples $SAMPLES --shots "$list" > "${OUT}_job$i.log" 2>&1 &
done
wait
grep -h "^FAIL" "${OUT}"_job*.log
python3 "$HERE/encode_preview.py" "$OUT" "$SND" "${OUT}_raw.mp4" --step $STEP --size 1280x720
ffmpeg -y -loglevel error -i "${OUT}_raw.mp4" \
  -vf "fps=$FPS,minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:me_mode=bidir" \
  -c:v libx264 -crf 18 -preset medium -c:a copy "$MP4"
echo FILMDONE
