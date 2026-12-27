#!/usr/bin/env bash
# Seeds 1 and 2 of A2, which also passed the early stop. One seed per GPU slot, after queue 3. Restartable.
cd "$(dirname "$0")/../../../.."
E=experiments/static_scene/studies/geometry_pipeline; ROOMS="office_view2 office1b apartment kitchen"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "geometry_pipeline/queue_3.sh" > /dev/null; do sleep 5; done
bash $E/train.sh A2 1 "$ROOMS" & bash $E/train.sh A2 2 "$ROOMS" &
wait; echo "$(date +%T) queue 4 done"
