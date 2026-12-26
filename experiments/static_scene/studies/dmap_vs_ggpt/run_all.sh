#!/usr/bin/env bash
# All arms, then the scores. Finished sequences are skipped, so it can be stopped and restarted.
#   ./run_all.sh                                   full run (299 sequences)
#   ./run_all.sh --limit 3                         pilot, 3 sequences per dataset
#   ./run_all.sh --datasets eth3d_4views 4ddress   some datasets
# Give the GPU to this alone: the run times are part of the comparison.
set -euo pipefail
cd "$(dirname "$0")"
ENVS=${ENVS:-/media/nguyen/conda/envs}
OUT=${DMAP_GGPT_OUT:-../../../../outputs/dmap_vs_ggpt}
mkdir -p "$OUT/logs"
tag=${TAG:-}
step() { echo "== $1 ($(date +%T))"; shift; "$@" > "$OUT/logs/$name$tag.log" 2>&1 || { tail -n 20 "$OUT/logs/$name$tag.log"; exit 1; }; tail -n 1 "$OUT/logs/$name$tag.log"; }
name=ggpt_sfm;     step "GGPT stage 1"             "$ENVS/ggpt/bin/python" run_ggpt_sfm.py "$@"
name=dmap;         step "DMap"                     "$ENVS/dmap/bin/python" run_dmap.py "$@"
name=ggpt_refine;  step "GGPT stage 2"             "$ENVS/ggpt/bin/python" run_ggpt_refine.py --geometry sfm "$@"
name=dmap_ggpt;    step "GGPT stage 2 on DMap"     "$ENVS/ggpt/bin/python" run_ggpt_refine.py --geometry dmap "$@"
name=score;        step "Scores"                   "$ENVS/ggpt/bin/python" score.py --tag "$tag" "$@"
echo "== done ($(date +%T)): $OUT/summary$tag.md"
