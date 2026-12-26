#!/usr/bin/env python3
"""All rooms and finished seeds: means, gain over Cont, seed spread and 95% intervals over spots.  python summarize.py"""

import csv
from pathlib import Path

import numpy as np

O = Path(__file__).resolve().parents[4] / "outputs/robot_height_views/scores"
ROOMS, V, rng = ["office_view2", "office1b", "apartment", "kitchen"], ["base", "cont", "high30", "low30", "difixpost"], np.random.default_rng(0)


def per_spot(room, v, s, which, m):
    d = {}
    for r in csv.DictReader(open(O / f"{room}_{v}_s{s}.csv")):
        if r["set"] == which:
            d.setdefault(int(r["spot"]), []).append(float(r[m]))
    return np.array([np.mean(d[k]) for k in sorted(d)])


for which in ("test_low", "test_high"):
    allgain = {}
    for room in ROOMS:
        seeds = [s for s in range(3) if all((O / f"{room}_{v}_s{s}.csv").exists() for v in V)]
        print(f"\n{room} {which}, seeds {seeds}")
        for v in V:
            line = f"  {v:10s}"
            for m, sign in (("psnr", 1), ("ssim", 1), ("lpips", -1)):
                x = np.array([per_spot(room, v, s, which, m) for s in seeds])
                g = sign * (x - np.array([per_spot(room, "cont", s, which, m) for s in seeds]))
                p = g.mean(0)
                b = p[rng.integers(0, len(p), (10000, len(p)))].mean(1)
                allgain.setdefault((v, m), []).append(g.mean())
                line += f" | {m} {x.mean():.3f} gain {g.mean():+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}] seed range {np.ptp(g.mean(1)):.3f}"
            print(line)
    print(f"\nmean gain over the four rooms, {which}:", {f"{v} {m}": round(float(np.mean(x)), 3) for (v, m), x in allgain.items() if v != "cont"})
