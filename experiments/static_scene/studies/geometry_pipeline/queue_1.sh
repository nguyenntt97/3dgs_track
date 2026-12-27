#!/usr/bin/env bash
# Baseline E1 and the first run of A2, B2, B3 (seed 0). Restartable.
cd "$(dirname "$0")/../../../.."
E=experiments/static_scene/studies/geometry_pipeline; D=data/geometry_pipeline; H=data/robot_height_views; O=outputs/geometry_pipeline
RADE=/media/nguyen/conda/envs/radegs/bin/python; ROOMS="office_view2 office1b apartment kitchen"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "geometry_pipeline/run_dmap.py" > /dev/null; do sleep 3; done
for r in $ROOMS; do
  [ -f $D/reference/disputed_$r.npz ] && [ $r != office_view2 ] || $RADE $E/disputed.py $r 2>/dev/null | tee -a $O/disputed.txt
  for c in "A2 dmap colmap" "B2 colmap dmap" "B3 colmap both"; do set -- $c; [ -f $D/scenes/$r/$1/sparse/0/points3D.ply ] || $RADE $E/make_scene.py $r $1 --cams $2 --points $3 2>/dev/null | tee -a $O/scenes.txt; done
done
score() { [ -f $O/scores/$1_E1_s$2.json ] && [ $O/scores/$1_E1_s$2.json -nt $D/reference/disputed_$1.npz ] || $RADE $E/score_model.py $1 E1_s$2=$H/models/$1/base_s$2/point_cloud/iteration_30000/point_cloud.ply >> $O/scores.txt 2>&1; }
for r in $ROOMS; do for s in 0 1 2; do [ -f $H/models/$r/base_s$s/done ] && score $r $s; done; done; echo "$(date +%T) baseline seeds 0 and 1 scored" | tee -a $O/log.txt
for r in apartment kitchen; do m=$H/models/$r/base_s2; [ -f $m/done ] && continue; mkdir -p $m; t=$(date +%s)
  $RADE experiments/static_scene/studies/preprocessing_benchmark/train_seeded.py 2 -s $PWD/$H/scenes/$r/base -m $PWD/$m -r 1 --use_decoupled_appearance 3 \
    --iterations 30000 --save_iterations 30000 --test_iterations 30000 --checkpoint_iterations 999999 > $m/train.out 2>&1 &&
  $RADE experiments/static_scene/studies/robot_height_views/render.py $r $m 30000 > $m/render.out 2>&1 && rm -rf $m/debug && echo $(( $(date +%s) - t )) > $m/done && score $r 2
  echo "$(date +%T) base $r seed 2 in $(cat $m/done) s" | tee -a $O/log.txt; done
for c in B2 A2 B3; do bash $E/train.sh $c 0 "$ROOMS"; done
echo "$(date +%T) queue 1 done"
