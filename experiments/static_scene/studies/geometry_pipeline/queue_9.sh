#!/usr/bin/env bash
# First run (seed 0) of F2: 30 real low photos added, on the winners so far (A1, B1, C1, D2, E1). Compare with D2. Restartable.
cd "$(dirname "$0")/../../../.."
E=experiments/static_scene/studies/geometry_pipeline; RADE=/media/nguyen/conda/envs/radegs/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GUIDE=prune TRAINER=$E/train_guided.py
for r in office_view2 office1b apartment kitchen; do
  [ -f data/geometry_pipeline/scenes/$r/F2/sparse/0/points3D.ply ] || $RADE $E/make_scene.py $r F2 --cams colmap --points colmap --low 2>/dev/null | tee -a outputs/geometry_pipeline/scenes.txt
done
bash $E/train.sh F2 0 "office_view2 kitchen" & bash $E/train.sh F2 0 "office1b apartment" &
wait; echo "$(date +%T) queue 9 done"
