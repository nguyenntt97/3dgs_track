#!/usr/bin/env bash
# Phase 2 ablations: V1_dedup_blur4px (A1+A2) and V1_dedup_blur_weight (A4), seed 0.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=${PY:-/media/nguyen/conda/envs/radegs/bin/python}
E=experiments/static_scene/studies/preprocessing_benchmark
B=data/preprocessing_benchmark
O=outputs/preprocessing_benchmark/ablations
SPLIT=$E/split_oic_5f_ais_seq1.json
TIMING=$B/prep/timing.json
mkdir -p "$O"

# Build inverse-blur weights JSON for V1_dedup: w = 1 / (1 + (blur_px / 2.0)^2) for GoPro, 1.0 for Quest
WJSON=$B/prep/weights_dedup_blur.json
$PY -c "
import json, math
from pathlib import Path
timing = json.loads(Path('$TIMING').read_text())['frames']
f_gopro = 562.374831
w = {}
for line in Path('$B/train/V1_dedup/sparse/0/images.txt').read_text().splitlines():
    e = line.split()
    if len(e) == 10 and e[9].startswith('gopro_'):
        slot = e[9].split('_')[1].split('.')[0]
        b = math.radians(timing[slot]['blur_deg']) * f_gopro
        w[Path(e[9]).stem] = 1.0 / (1.0 + (b / 2.0) ** 2)
Path('$WJSON').write_text(json.dumps(w))
vals = list(w.values())
print(f'Wrote {len(vals)} GoPro weights: min={min(vals):.3f}, median={sorted(vals)[len(vals)//2]:.3f}, max={max(vals):.3f}')
"

# 1. V1_dedup_blur4px (A1 + A2)
m=$B/models/V1_dedup_blur4px_s0; ds=$B/train/V1_dedup_blur4px; mkdir -p "$m"
if [ ! -f "$m/done" ]; then
  $PY $E/make_ablation_set.py --src $B/ba/V1/dataset --split $SPLIT --dst "$ds" --timing $TIMING --dedup-gopro --max-blur-px 4.0
  s0=$(date +%s)
  $PY $E/train_seeded.py 0 -s "$PWD/$ds" -m "$PWD/$m" -r 1 --use_decoupled_appearance 3 \
    --iterations 30000 --save_iterations 30000 --test_iterations 30000 --checkpoint_iterations 999999 > "$m/train.out" 2>&1
  echo "$(( $(date +%s) - s0 ))" > "$m/done"; rm -rf "$m/debug"
fi
if [ ! -f "$O/V1_dedup_blur4px_s0.json" ]; then
  $PY $E/score_nvs.py --model "$m" --ba $B/ba/V1 --lens-from $B/ba/V0 $B/ba/V1 --streams left right gopro \
    --out "$O/V1_dedup_blur4px_s0.csv" > "$m/score.out" 2>&1
fi
echo "== V1_dedup_blur4px (train $(cat "$m/done") s) =="; cat "$m/score.out"

# 2. V1_dedup_blur_weight (A4: soft inverse-blur weighting on V1_dedup)
m=$B/models/V1_dedup_blur_weight_s0; ds=$B/train/V1_dedup; mkdir -p "$m"
if [ ! -f "$m/done" ]; then
  s0=$(date +%s)
  $PY $E/train_weighted.py 0 "$PWD/$WJSON" -s "$PWD/$ds" -m "$PWD/$m" -r 1 --use_decoupled_appearance 3 \
    --iterations 30000 --save_iterations 30000 --test_iterations 30000 --checkpoint_iterations 999999 > "$m/train.out" 2>&1
  echo "$(( $(date +%s) - s0 ))" > "$m/done"; rm -rf "$m/debug"
fi
if [ ! -f "$O/V1_dedup_blur_weight_s0.json" ]; then
  $PY $E/score_nvs.py --model "$m" --ba $B/ba/V1 --lens-from $B/ba/V0 $B/ba/V1 --streams left right gopro \
    --out "$O/V1_dedup_blur_weight_s0.csv" > "$m/score.out" 2>&1
fi
echo "== V1_dedup_blur_weight (train $(cat "$m/done") s) =="; cat "$m/score.out"
