#!/usr/bin/env bash
# Is Quest-only better just because each Quest image is seen more often? Two controls with equal views per image:
#   Q20k   Quest only, 20,000 iterations: as many visits per image as V1 at 30,000 (30000 * 2794 / 4189 = 20010)
#   V145k  V1, 45,000 iterations:         as many visits per image as Q at 30,000  (30000 * 4189 / 2794 = 44979)
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=${PY:-/media/nguyen/conda/envs/radegs/bin/python}
E=experiments/static_scene/studies/preprocessing_benchmark; B=data/preprocessing_benchmark; O=outputs/preprocessing_benchmark/levelC_controls
mkdir -p $O
run() { # name variant iterations streams...
  local n=$1 v=$2 it=$3; shift 3; local m=$B/models/${n}_s0; mkdir -p "$m"
  if [ ! -f "$m/done" ]; then
    $PY $E/train_seeded.py 0 -s "$PWD/$B/train/$v" -m "$PWD/$m" -r 1 --use_decoupled_appearance 3 --iterations $it \
      --save_iterations $it --test_iterations $it --checkpoint_iterations 999999 > "$m/train.out" 2>&1
    touch "$m/done"; rm -rf "$m/debug"
  fi
  $PY $E/score_nvs.py --model "$m" --iteration $it --ba $B/ba/$v --lens-from $B/ba/V0 $B/ba/V1 --streams "$@" \
    --out $O/${n}_s0.csv > "$m/score.out" 2>&1
  echo "== $n"; cat "$m/score.out"
}
run Q20k Q 20000 left right
run V145k V1 45000 left right gopro
