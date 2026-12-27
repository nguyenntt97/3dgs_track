#!/usr/bin/env python3
"""Compare a candidate with its reference and apply the adoption rule of PLAN.md.  python compare.py REFERENCE CANDIDATE   (CPU, seconds)

Uses every room and seed that both have. Change = candidate minus reference, averaged over seeds and then rooms. Intervals (95%) resample the
held-out camera spots of each room. Spread is the standard deviation between seeds of the same variant, for the four-room mean.
"""

import csv
import json
import sys

import numpy as np

from common import OUT, ROOMS

ref, cand = sys.argv[1:3]
S = OUT / "scores"
BETTER = dict(off5=-1, front=-1, depth_cm=-1, floor_abs=-1, floor_sd=-1, disagree=-1, psnr=1, lpips=-1)
NAV = dict(iou=1, phantom=-1, missing=-1, routed=1, crossing=-1, wall_cm=-1, iou30=1, missing30=-1)
rows = lambda r, v, s: list(csv.DictReader(open(S / f"{r}_{v}_s{s}.csv")))  # noqa: E731
have = {r: [s for s in range(3) if all((S / f"{r}_{v}_s{s}.json").exists() for v in (ref, cand))] for r in ROOMS}
have = {r: s for r, s in have.items() if s}
rng = np.random.default_rng(0)
print(f"## {cand} against {ref}: " + ", ".join(f"{r} seeds {s}" for r, s in have.items()))


def table(v, st, k):
    """{room: seeds x spots}, the mean over the photos of each spot"""
    out = {}
    for r, seeds in have.items():
        m = []
        for s in seeds:
            d = {}
            for q in rows(r, v, s):
                if q["set"] == st and q["floor_cm" if k == "floor_abs" else k] != "":
                    d.setdefault(q["spot"], []).append(abs(float(q["floor_cm"])) if k == "floor_abs" else float(q[k]))
            m.append([np.mean(d[p]) for p in sorted(d)])
        out[r] = np.array(m)
    return out


def spread(a, b):
    """Seed-to-seed standard deviation of the mean over rooms, pooled over the two variants. a, b: {room: value per seed}"""
    n = min(len(x) for x in a.values())
    if n < 2:
        return float("nan")
    return float(np.sqrt(np.mean([np.var(np.mean([x[:n] for x in q.values()], 0), ddof=1) for q in (a, b)])))


def verdict(change, sd, lo, hi, sign, room_change, room_sd):
    if np.isnan(sd):
        return "one seed"
    good, bad = sign * change > 2 * sd, sign * change < -2 * sd
    ci = (lo > 0 or hi < 0) if lo is not None else True
    worse = [r for r in room_change if sign * room_change[r] < -2 * room_sd[r]]
    return ("BETTER" if good and ci and not worse else "WORSE" if bad and ci else "same") + (f" (worse in {', '.join(worse)})" if worse else "")


print("| Views | Metric | Reference | Candidate | Change | 95% interval | Seed spread | Rule | Per room |\n|" + " :--- |" * 9)
for st in ("test_low", "test_high"):
    for k, sign in BETTER.items():
        a, b = table(ref, st, k), table(cand, st, k)
        pr = {r: float((b[r] - a[r]).mean()) for r in have}
        boot = []
        for _ in range(2000):
            boot.append(np.mean([(b[r] - a[r]).mean(0)[rng.integers(a[r].shape[1], size=a[r].shape[1])].mean() for r in have]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        am, bm = {r: a[r].mean(1) for r in have}, {r: b[r].mean(1) for r in have}
        sd = spread(am, bm)
        rsd = {r: float(np.sqrt((np.var(am[r], ddof=1) + np.var(bm[r], ddof=1)) / 2)) if len(am[r]) > 1 else np.nan for r in have}
        f = (lambda x: f"{100 * x:.2f}%") if k in ("off5", "front", "disagree") else (lambda x: f"{x:.3f}")
        c = np.mean(list(pr.values()))
        print(f"| {st[5:]} | {k} | {f(np.mean([x.mean() for x in am.values()]))} | {f(np.mean([x.mean() for x in bm.values()]))} | {f(c)} | {f(lo)} to {f(hi)} | {f(sd)} | "
              f"{verdict(c, sd, lo, hi, sign, pr, rsd)} | {' / '.join(f(x) for x in pr.values())} |")
for k, sign in NAV.items():
    g = lambda v: {r: np.array([json.loads((S / f"{r}_{v}_s{s}.json").read_text())[k] for s in have[r]]) for r in have}  # noqa: E731
    a, b = g(ref), g(cand)
    pr = {r: float((b[r] - a[r]).mean()) for r in have}
    rsd = {r: float(np.sqrt((np.var(a[r], ddof=1) + np.var(b[r], ddof=1)) / 2)) if len(a[r]) > 1 else np.nan for r in have}
    c, sd = np.mean(list(pr.values())), spread(a, b)
    f = (lambda x: f"{x:.3f}") if k == "wall_cm" else (lambda x: f"{100 * x:.2f}%")
    print(f"| map | {k} | {f(np.mean([x.mean() for x in a.values()]))} | {f(np.mean([x.mean() for x in b.values()]))} | {f(c)} | – | {f(sd)} | {verdict(c, sd, None, None, sign, pr, rsd)} | "
          f"{' / '.join(f(x) for x in pr.values())} |")
