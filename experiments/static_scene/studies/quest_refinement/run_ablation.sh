#!/usr/bin/env bash
# Train and score the variants on the Quest cameras.  usage: run_ablation.sh "Q R F D RFD" "0 1 2"
#   Q    current Quest-only model (sparse BA, trajectory may only drift slowly; its three trained models are reused)
#   R    + rolling shutter         F    + free pose per image
#   D    + DMap poses and points   RFD  rolling shutter, free poses and DMap points together
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=${PY:-/media/nguyen/conda/envs/radegs/bin/python}
E=experiments/static_scene/studies/quest_refinement; W=data/quest_refinement; O=outputs/quest_refinement; QB=data/preprocessing_benchmark/ba/Q
mkdir -p $W/train $W/models $O/scores
for seed in $2; do for v in $1; do
  ba=$QB; poses=(); points=(); tr=(); sc=()
  case $v in
    Q)   ;;
    R)   ba=$W/ba/RS; tr=(--rs-grid $W/rs_grid.npz); sc=(--rs) ;;
    F)   poses=(--poses $W/ba/free/poses.npz) ;;
    D)   poses=(--poses $W/ba/dmap/poses.npz); points=(--points $W/points/dmap.ply) ;;
    P)   points=(--points $W/points/dmap.ply) ;;
    RF)  ba=$W/ba/RS; poses=(--poses $W/ba/RS_free/poses.npz); tr=(--rs-grid $W/rs_grid.npz); sc=(--rs) ;;
    RFD) ba=$W/ba/RS; poses=(--poses $W/ba/RS_free/poses.npz); points=(--points $W/points/dmap_RS.ply); tr=(--rs-grid $W/rs_grid.npz); sc=(--rs) ;;
    *)   echo "unknown variant $v"; exit 2 ;;
  esac
  m=$W/models/${v}_s$seed
  if [ "$v" = Q ]; then m=data/preprocessing_benchmark/models/Q_s$seed; fi
  if [ ! -f "$m/done" ]; then
    mkdir -p "$m"
    $PY $E/make_set.py --ba $ba "${poses[@]}" "${points[@]}" --dst $W/train/$v
    s0=$(date +%s)
    $PY $E/train_refined.py "$seed" "${tr[@]}" -s "$PWD/$W/train/$v" -m "$PWD/$m" -r 1 --use_decoupled_appearance 3 \
      --iterations "${ITERS:-30000}" --save_iterations "${ITERS:-30000}" --test_iterations "${ITERS:-30000}" --checkpoint_iterations 999999 > "$m/train.out" 2>&1
    echo "$(( $(date +%s) - s0 ))" > "$m/done"
    rm -rf "$m/debug"
  fi
  if [ ! -f $O/scores/${v}_s$seed.json ]; then
    $PY $E/score_quest.py --model "$m" --ba $ba "${poses[@]}" "${sc[@]}" --rs-grid $W/rs_grid.npz \
      --save $W/pairs/${v}_s$seed --out $O/scores/${v}_s$seed.csv > "$W/score_${v}_s$seed.out" 2>&1
  fi
  echo "$(date +%H:%M) finished $v seed $seed: train $(cat "$m/done") s"
done; done
