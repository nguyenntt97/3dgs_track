#!/usr/bin/env bash
# First run of B4 (seed 0), after queue 1. B5 was rejected in the trial. Restartable.
cd "$(dirname "$0")/../../../.."
E=experiments/static_scene/studies/geometry_pipeline; RADE=/media/nguyen/conda/envs/radegs/bin/python; ROOMS="office_view2 office1b apartment kitchen"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "geometry_pipeline/queue_1.sh|geometry_pipeline/trial_ggpt.py" > /dev/null; do sleep 5; done
for r in $ROOMS; do
  [ -f data/geometry_pipeline/ggpt/$r.ply ] || $RADE $E/export_points.py $r 2>/dev/null
  for c in "B4 omega"; do set -- $c; [ -f data/geometry_pipeline/scenes/$r/$1/sparse/0/points3D.ply ] || $RADE $E/make_scene.py $r $1 --cams colmap --points $2 2>/dev/null | tee -a outputs/geometry_pipeline/scenes.txt; done
done
for c in B4; do bash $E/train.sh $c 0 "$ROOMS"; done
echo "$(date +%T) queue 2 done"
