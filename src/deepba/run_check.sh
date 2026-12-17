#!/bin/bash
# Steps 2-4: match categories as they finish downloading, then overfit 1 and 20 real scenes.
set -e
cd "$(dirname "$0")"; PY=../../data/envs/deepba/bin/python; D=../../data/co3dv2; O=../../data/deepba_runs
while :; do
  n=$(ls $D/parts/*.json | wc -l)
  $PY match.py --batch 8
  [ "$n" -eq 41 ] && break
  sleep 20
done
echo MATCHING DONE
$PY train.py --overfit 1 --steps 600 --warmup 50 --eval-every 200 --out $O/overfit1
$PY train.py --overfit 20 --steps 3000 --warmup 200 --eval-every 500 --out $O/overfit20
