#!/usr/bin/env bash
# First run (seed 0) of D2 (prune stray Gaussians) and E2 (PGSR), both on A1, B1, C1. One GPU slot each. Restartable.
cd "$(dirname "$0")/../../../.."
E=experiments/static_scene/studies/geometry_pipeline; ROOMS="office_view2 office1b apartment kitchen"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SCENE=B1
GUIDE=prune TRAINER=$E/train_guided.py bash $E/train.sh D2 0 "$ROOMS" &
TRAINER=$E/train_pgsr.py bash $E/train.sh E2 0 "$ROOMS" &
wait; echo "$(date +%T) queue 7 done"
