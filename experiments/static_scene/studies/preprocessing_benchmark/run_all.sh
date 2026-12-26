#!/usr/bin/env bash
# The whole benchmark, one GPU job at a time where memory is tight. Existing bundle adjustments, models and scores are kept.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=${PY:-/media/nguyen/conda/envs/radegs/bin/python}; DN=${DN:-/media/nguyen/conda/envs/dn-splatter/bin/python}
E=experiments/static_scene/studies/preprocessing_benchmark; B=data/preprocessing_benchmark; O=outputs/preprocessing_benchmark
for f in timing.json sync_gyro.json depth_eval.npz; do [ -f $B/prep/$f ] || { echo "missing $B/prep/$f: run src/preprocess/audit.py, src/preprocess/sync_gyro.py and $E/export_depth.py first (see --help)"; exit 1; }; done
for v in V0 V1 Q; do [ -f $B/ba/$v/ba_result.json ] || bash $E/run_ba.sh $v; done
[ -f $O/levelA_ba.json ] || $PY $E/inject.py --out $B/levelA --summary $O/levelA_ba.json
[ -f $O/start_value.json ] || $PY $E/start_value.py --out $B/start_value --summary $O/start_value.json
$DN $E/score_geometry.py --ba $B/ba --variants V0 V1 --out $O
bash $E/run_nvs.sh "V0 V1 Q" "0 1 2"
$DN $E/summarize.py --dir $O/levelC
bash $E/run_controls.sh
$DN $E/compare_controls.py
