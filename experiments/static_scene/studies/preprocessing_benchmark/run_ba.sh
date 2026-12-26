#!/usr/bin/env bash
# Full bundle adjustment of one variant on the shared tracks and split.  usage: run_ba.sh V0|V1|Q|V3
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=${PY:-/media/nguyen/conda/envs/radegs/bin/python}
B=data/preprocessing_benchmark; D=data/processed/oic_5f_ais_seq1_ba; V=$1
DS=data/processed/oic_5f_ais_seq1_radegs; TR=$D/colmap/tracks.npz
case $V in
  V0) X=() ;;                                                   # current pipeline
  V1) X=(--frame-times $B/prep/timing.json) ;;                  # + repeated GoPro frames fixed
  Q)  X=(--drop-streams gopro) ;;                               # Quest cameras only
  V3) X=(--frame-times $B/prep/timing_select.json); DS=$B/select/dataset; TR=$B/select/colmap/tracks.npz ;;  # + sharpest GoPro frames, matched again
  *)  echo "unknown variant $V"; exit 2 ;;
esac
mkdir -p $B/ba/$V
$PY src/ba_sync.py --dataset $DS --traj $D/quest_traj.npz \
  --recording data/input/oic_5f_ais/quest/seq1 --tracks $TR --out $B/ba/$V \
  --holdout experiments/static_scene/studies/preprocessing_benchmark/split_oic_5f_ais_seq1.json \
  --refine-gopro-focal --refine-gopro-distortion "${X[@]}" > $B/ba/$V/run.out 2>&1
