#!/usr/bin/env bash
# Refined poses and points for every candidate (about 1.5-2 h, up to 13 GB of GPU memory). Finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=${PY:-/media/nguyen/conda/envs/radegs/bin/python}; DPY=${DPY:-/media/nguyen/conda/envs/dmap/bin/python}
E=experiments/static_scene/studies/quest_refinement; W=data/quest_refinement; Q=data/preprocessing_benchmark/ba/Q; D=data/processed/oic_5f_ais_seq1_ba
mkdir -p $W/ba/RS
# 1. rolling shutter: same solve as Q plus one readout time for the Quest cameras
[ -f $W/ba/RS/dataset/conversion.json ] || $PY src/ba_sync.py --dataset data/processed/oic_5f_ais_seq1_radegs --traj $D/quest_traj.npz \
  --recording data/input/oic_5f_ais/quest/seq1 --tracks $D/colmap/tracks.npz --out $W/ba/RS \
  --holdout experiments/static_scene/studies/preprocessing_benchmark/split_oic_5f_ais_seq1.json --refine-gopro-focal --refine-gopro-distortion \
  --drop-streams gopro --refine-quest-readout > $W/ba/RS/run.out 2>&1
# 2. free pose per image, on Q and on the rolling-shutter solve
[ -f $W/ba/free/poses.npz ] || $PY $E/free_pose_ba.py --ba $Q --out $W/ba/free
[ -f $W/ba/RS_free/poses.npz ] || $PY $E/free_pose_ba.py --ba $W/ba/RS --out $W/ba/RS_free
# 3. DMap, 70 overlapping windows
$DPY $E/run_dmap.py --out $W/dmap > $W/dmap.out 2>&1
$PY $E/merge_dmap.py --ba $Q --dmap $W/dmap --out $W/ba/dmap
$PY $E/free_pose_ba.py --ba $Q --out $W/ba/dmap/validation --poses $W/ba/dmap/poses.npz
echo prepared
# 4. rolling-shutter shifts, and DMap's points as starting clouds in the Q and rolling-shutter worlds
[ -f $W/rs_grid.npz ] || $PY $E/rolling_shutter.py --ba $W/ba/RS --depth-ba $Q --depth-model data/preprocessing_benchmark/models/Q_s0 --out $W/rs_grid.npz
$PY $E/merge_dmap.py --ba $W/ba/RS --dmap $W/dmap --out $W/ba/dmap_RS > /dev/null
$PY $E/merge_points.py --dmap $W/dmap --windows $W/ba/dmap/windows.json --like $Q/dataset/sparse/0/points3D.ply --out $W/points/dmap.ply
$PY $E/merge_points.py --dmap $W/dmap --windows $W/ba/dmap_RS/windows.json --like $W/ba/RS/dataset/sparse/0/points3D.ply --out $W/points/dmap_RS.ply
echo "all inputs ready"
