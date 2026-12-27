#!/usr/bin/env bash
# Seeds 1 and 2 of the starting points that passed the early stop: B3 and B2, one GPU slot each. Restartable.
cd "$(dirname "$0")/../../../.."
E=experiments/static_scene/studies/geometry_pipeline; ROOMS="office_view2 office1b apartment kitchen"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash $E/train.sh B3 "1 2" "$ROOMS" &
( while pgrep -f "geometry_pipeline/queue_1.sh" > /dev/null; do sleep 5; done; bash $E/train.sh B2 "1 2" "$ROOMS" ) &
wait; echo "$(date +%T) queue 3 done"
