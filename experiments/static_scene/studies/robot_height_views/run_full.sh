#!/usr/bin/env bash
# Step 4: four rooms, three seeds, without Difix3D. Seed 0 of every room comes first, so an early stop still leaves a complete set.
# Restartable: finished steps are skipped, and a run cut off half way starts again.   bash run_full.sh [STOP_AT, e.g. 07:45]
set -uo pipefail
cd "$(dirname "$0")/../../../.."
E=$PWD/experiments/static_scene/studies/robot_height_views; D=$PWD/data/robot_height_views; O=$PWD/outputs/robot_height_views
RADE=/media/nguyen/conda/envs/radegs/bin/python; DIFIX=/media/nguyen/conda/envs/difix/bin/python
if [ -n "${1:-}" ]; then
  t=$(( $(date -d "$1" +%s) - $(date +%s) )); [ $t -gt 0 ] || t=$(( t + 86400 ))
  exec timeout --signal=TERM --kill-after=60 $t bash "$0"      # timeout stops this script and everything it started
fi
log() { echo "$(date +%T) $*" >> $O/run_full.log; }
base() { local m=$D/models/$1/base_s$2; [ -f $m/done ] && return; mkdir -p $m; local s0=$(date +%s)
  $RADE experiments/static_scene/studies/preprocessing_benchmark/train_seeded.py $2 -s $D/scenes/$1/base -m $m -r 1 --use_decoupled_appearance 3 \
    --iterations 30000 --save_iterations 30000 --test_iterations 30000 --checkpoint_iterations 999999 > $m/train.out 2>&1 &&
  $RADE $E/render.py $1 $m 30000 > $m/render.out 2>&1 && rm -rf $m/debug && echo $(( $(date +%s) - s0 )) > $m/done; }
cont() { local m=$D/models/$1/$3_s$2; [ -f $m/done ] && return; mkdir -p $m; local s0=$(date +%s)
  $RADE $E/continue_training.py $1 $3 $2 $D/models/$1/base_s$2 $m > $m/train.out 2>&1 &&
  $RADE $E/render.py $1 $m 10000 > $m/render.out 2>&1 && rm -rf $m/debug && echo $(( $(date +%s) - s0 )) > $m/done; }
post() { local m=$D/models/$1/difixpost_s$2; [ -f $m/done ] && return; mkdir -p $m
  $DIFIX $E/repair_post.py $1 $D/models/$1/base_s$2 $m > $m/repair.out 2>&1 && touch $m/done; }
for r in apartment kitchen; do [ -f $D/scenes/$r/labels.npz ] || $RADE $E/labels.py $r > $O/labels_$r.txt 2>&1 & done
for s in 0 1 2; do for r in office_view2 office1b apartment kitchen; do
  base $r $s; [ -f $D/models/$r/base_s$s/done ] || { log "FAILED base $r $s"; continue; }
  cont $r $s cont & a=$!; cont $r $s high30 & b=$!; wait $a $b        # two at a time fit in GPU memory
  cont $r $s low30 & a=$!; post $r $s & b=$!; wait $a $b
  while [ ! -f $D/scenes/$r/labels.npz ] && pgrep -f "labels.py $r" > /dev/null; do sleep 5; done
  a=; for v in base cont high30 low30 difixpost; do
    [ -f $D/models/$r/${v}_s$s/done ] || { log "FAILED $v $r $s"; continue; }
    [ -f $O/scores/${r}_${v}_s$s.csv ] || a="$a ${v}_s$s=$D/models/$r/${v}_s$s"; done
  [ -z "$a" ] || $RADE $E/score.py $r $a >> $O/scores.txt 2>&1 || log "FAILED score $r $s"
  log "finished $r seed $s"
done; done
wait; log "ALL DONE"
