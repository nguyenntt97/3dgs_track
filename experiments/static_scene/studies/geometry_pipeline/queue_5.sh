#!/usr/bin/env bash
# First run (seed 0) of C2, depth guidance, on COLMAP's cameras and points (A1, B1). After queue 4. office1b is done. Restartable.
cd "$(dirname "$0")/../../../.."
E=experiments/static_scene/studies/geometry_pipeline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GUIDE=depth SCENE=B1 TRAINER=$E/train_guided.py
while pgrep -f "geometry_pipeline/queue_4.sh" > /dev/null; do sleep 5; done
bash $E/train.sh C2 0 "office_view2 apartment" & bash $E/train.sh C2 0 kitchen &
wait; echo "$(date +%T) queue 5 done"
