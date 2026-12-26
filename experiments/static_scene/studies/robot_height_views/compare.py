#!/usr/bin/env python3
"""Paired gain over the control on held-out low photos, with 95% intervals from resampling spots.  python compare.py ROOM CONTROL NAME [NAME ...]"""

import csv
import sys

import numpy as np

from pathlib import Path

O = Path(__file__).resolve().parents[4] / "outputs/robot_height_views/scores"
room, ctl, names = sys.argv[1], sys.argv[2], sys.argv[3:]
read = lambda n: {r["image"]: r for r in csv.DictReader(open(O / f"{room}_{n}.csv"))}  # noqa: E731
c, rng = read(ctl), np.random.default_rng(0)
for n in names:
    x = read(n)
    for s in ("test_low", "test_high"):
        ims = [i for i in c if c[i]["set"] == s]
        spots = sorted({c[i]["spot"] for i in ims})
        line = []
        for m, sign in (("psnr", 1), ("ssim", 1), ("lpips", -1)):
            per = np.array([np.mean([sign * (float(x[i][m]) - float(c[i][m])) for i in ims if c[i]["spot"] == p]) for p in spots])
            b = per[rng.integers(0, len(per), (10000, len(per)))].mean(1)
            line.append(f"{m} gain {per.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
        print(f"{n:14s}{s:10s}{len(spots)} spots  " + "  ".join(line))
