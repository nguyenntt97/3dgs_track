#!/usr/bin/env bash
# Seeds 1 and 2 of C2, which passed the early stop. One seed per GPU slot. Restartable.
cd "$(dirname "$0")/../../../.."
E=experiments/static_scene/studies/geometry_pipeline; ROOMS="office_view2 office1b apartment kitchen"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GUIDE=depth SCENE=B1 TRAINER=$E/train_guided.py
bash $E/train.sh C2 1 "$ROOMS" & bash $E/train.sh C2 2 "$ROOMS" &
wait; echo "$(date +%T) queue 6 done"
