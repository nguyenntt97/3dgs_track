#!/usr/bin/env bash
# Level C: train RaDe-GS and score it.  usage: run_nvs.sh "V0 V1 Q" "0 1 2"
# Q shares V1's scoring crop but is only scored on the Quest cameras (it has no GoPro calibration).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=${PY:-/media/nguyen/conda/envs/radegs/bin/python}
E=experiments/static_scene/studies/preprocessing_benchmark; B=data/preprocessing_benchmark; O=outputs/preprocessing_benchmark
SPLIT=$E/split_oic_5f_ais_seq1.json
for seed in $2; do for v in $1; do
  drop=(); streams=(left right gopro); ba=$v; t=$v; blur=(--timing $B/prep/timing_select.json --max-blur-px)
  case $v in
    V5a) ba=V3; drop=("${blur[@]}" 10) ;;                                     # V3 without GoPro images above 10 px of blur
    V5b) ba=V3; drop=("${blur[@]}" 5) ;;                                      # ... above 5 px
    R5)  ba=V3; drop=("${blur[@]}" 5 --random-seed "$seed"); t=R5_s$seed ;;   # control: as many dropped as V5b, at random
  esac
  if [ "$v" = Q ]; then drop=(--drop-streams gopro); streams=(left right); fi
  m=$B/models/${v}_s$seed; mkdir -p "$m" $O/levelC
  if [ ! -f "$m/done" ]; then
    $PY $E/make_train_set.py --src $B/ba/$ba/dataset --split $SPLIT --dst $B/train/$t "${drop[@]}"
    s0=$(date +%s)
    # same options as the project's earlier runs: full resolution, per-image exposure
    $PY $E/train_seeded.py "$seed" -s "$PWD/$B/train/$t" -m "$PWD/$m" -r 1 --use_decoupled_appearance 3 \
      --iterations 30000 --save_iterations 30000 --test_iterations 30000 --checkpoint_iterations 999999 > "$m/train.out" 2>&1
    echo "$(( $(date +%s) - s0 ))" > "$m/done"
    rm -rf "$m/debug"
  fi
  if [ ! -f $O/levelC/${v}_s$seed.json ]; then
    $PY $E/score_nvs.py --model "$m" --ba $B/ba/$ba --lens-from $B/ba/V0 $B/ba/V1 --streams "${streams[@]}" \
      --save $O/levelC/pairs_${v}_s$seed --out $O/levelC/${v}_s$seed.csv > "$m/score.out" 2>&1
  fi
  echo "finished $v seed $seed: train $(cat "$m/done") s"
done; done
