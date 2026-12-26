#!/usr/bin/env bash
# Pilot: office_view2, seed 0. The base model is trained first (see README). Restartable: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
E=$PWD/experiments/static_scene/studies/robot_height_views; D=$PWD/data/robot_height_views; R=${1:-office_view2}; S=${2:-0}
RADE=/media/nguyen/conda/envs/radegs/bin/python; DIFIX=/media/nguyen/conda/envs/difix/bin/python; M=$D/models/$R
for v in ${VARIANTS:-cont high30 low30 difix3d}; do
  m=$M/${v}_s$S; mkdir -p "$m"
  if [ ! -f "$m/done" ]; then
    py=$RADE; [ "$v" = difix3d ] && py=$DIFIX
    s0=$(date +%s); $py $E/continue_training.py $R $v $S "$M/base_s$S" "$m" > "$m/train.out" 2>&1
    $RADE $E/render.py $R "$m" 10000; rm -rf "$m/debug"; echo $(( $(date +%s) - s0 )) > "$m/done"
  fi
done
