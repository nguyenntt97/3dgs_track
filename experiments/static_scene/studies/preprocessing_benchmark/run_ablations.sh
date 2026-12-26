#!/usr/bin/env bash
# Run A1 (dedup) and A2 (gyro blur threshold) ablations on V1, seed 0.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=${PY:-/media/nguyen/conda/envs/radegs/bin/python}
E=experiments/static_scene/studies/preprocessing_benchmark
B=data/preprocessing_benchmark
O=outputs/preprocessing_benchmark/ablations
SPLIT=$E/split_oic_5f_ais_seq1.json
TIMING=$B/prep/timing.json
mkdir -p "$O"

run_one() {
  local name=$1; shift
  local m=$B/models/${name}_s0
  local ds=$B/train/${name}
  mkdir -p "$m"
  if [ ! -f "$m/done" ]; then
    $PY $E/make_ablation_set.py --src $B/ba/V1/dataset --split $SPLIT --dst "$ds" --timing $TIMING "$@"
    local s0
    s0=$(date +%s)
    $PY $E/train_seeded.py 0 -s "$PWD/$ds" -m "$PWD/$m" -r 1 --use_decoupled_appearance 3 \
      --iterations 30000 --save_iterations 30000 --test_iterations 30000 --checkpoint_iterations 999999 \
      > "$m/train.out" 2>&1
    echo "$(( $(date +%s) - s0 ))" > "$m/done"
    rm -rf "$m/debug"
  fi
  if [ ! -f "$O/${name}_s0.json" ]; then
    $PY $E/score_nvs.py --model "$m" --ba $B/ba/V1 --lens-from $B/ba/V0 $B/ba/V1 --streams left right gopro \
      --out "$O/${name}_s0.csv" > "$m/score.out" 2>&1
  fi
  echo "== $name (train $(cat "$m/done") s) =="
  cat "$m/score.out"
}

run_one V1_dedup --dedup-gopro
run_one V1_blur4px --max-blur-px 4.0
run_one V1_blur6px --max-blur-px 6.0
