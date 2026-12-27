#!/usr/bin/env bash
# Train and score one candidate in the given rooms and seeds. Restartable: finished steps are skipped.
#   bash train.sh ID "SEEDS" "ROOMS" [extra train.py options]      the training folder must exist (make_scene.py)
set -uo pipefail
cd "$(dirname "$0")/../../../.."
id=$1; seeds=$2; rooms=$3; shift 3
E=$PWD/experiments/static_scene/studies/geometry_pipeline; D=$PWD/data/geometry_pipeline; O=$PWD/outputs/geometry_pipeline
RADE=/media/nguyen/conda/envs/radegs/bin/python
for s in $seeds; do for r in $rooms; do
  m=$D/models/$r/${id}_s$s; ply=$m/point_cloud/iteration_30000/point_cloud.ply
  mkdir -p $m; exec 9> $m/.lock; flock 9      # two queues may reach the same run: the second waits, then skips it
  if [ ! -f $m/done ]; then
    t=$(date +%s)
    $RADE ${TRAINER:-experiments/static_scene/studies/preprocessing_benchmark/train_seeded.py} $s -s $D/scenes/$r/${SCENE:-$id} -m $m -r 1 --use_decoupled_appearance 3 \
      --iterations 30000 --save_iterations 30000 --test_iterations 30000 --checkpoint_iterations 999999 "$@" > $m/train.out 2>&1 \
      && [ -f $ply ] && rm -rf $m/debug && echo $(( $(date +%s) - t )) > $m/done
  fi
  [ -f $m/done ] || { echo "$(date +%T) FAILED train $id $r $s" | tee -a $O/log.txt; continue; }
  [ -f $O/scores/${r}_${id}_s$s.json ] || $RADE $E/score_model.py $r ${id}_s$s=$ply$([ -d $m/own ] && echo @$m/own) >> $O/scores.txt 2>&1 || { echo "$(date +%T) FAILED score $id $r $s" | tee -a $O/log.txt; continue; }
  echo "$(date +%T) finished $id $r seed $s in $(cat $m/done) s" | tee -a $O/log.txt
done; done
