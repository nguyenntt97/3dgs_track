#!/usr/bin/env python3
"""Level C table: mean over views, seed-to-seed spread, and the adoption rule (gain > 2 x spread)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ba_blocks import paired_ci

METRICS = {"fixed_psnr": 1, "fixed_ssim": 1, "fixed_lpips": -1, "aligned_psnr": 1, "aligned_ssim": 1, "aligned_lpips": -1,
           "shift_deg": -1, "shift_mm": -1}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=Path("outputs/preprocessing_benchmark/levelC"))
    ap.add_argument("--base", default="V0")
    a = ap.parse_args()
    D = []
    J = []
    for p in sorted(a.dir.glob("*_s?.csv")):
        v, s = p.stem.rsplit("_s", 1)
        D.append(pd.read_csv(p).assign(variant=v, seed=int(s)))
        J.append(dict(json.loads(p.with_suffix(".json").read_text()), variant=v, seed=int(s)))
    d = pd.concat(D)
    d["cam"] = np.where(d.stream == "gopro", "gopro", "quest")
    rows = []
    for (cam, split), x in d.groupby(["cam", "split"]):
        for m, sign in METRICS.items():
            if x[m].notna().sum() == 0:
                continue
            per = x.groupby(["variant", "seed"])[m].mean().unstack()
            row = dict(camera=cam, split=split, metric=m)
            for v in per.index:
                row[v] = per.loc[v].mean()
                row[f"{v} sd"] = per.loc[v].std(ddof=1)
            for v in per.index:
                if v == a.base or a.base not in per.index:
                    continue
                gain = sign * (row[v] - row[a.base])
                sd = np.nanmax([row[f"{v} sd"], row[f"{a.base} sd"]])
                lo, hi = paired_ci(x, a.base, v, m)
                row[f"{v}-{a.base}"] = row[v] - row[a.base]
                row[f"{v}-{a.base} CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
                row[f"{v} verdict"] = "better" if gain > 2 * sd else "worse" if gain < -2 * sd else "same"
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(a.dir.parent / "levelC_summary.csv", index=False)
    print(r.round(3).to_string(index=False))
    j = pd.DataFrame(J).groupby("variant")[["depth_absrel", "depth_absrel_scaled", "depth_bias", "n_gaussians"]].agg(["mean", "std"])
    j.to_csv(a.dir.parent / "levelC_depth.csv")
    print(j.round(4).to_string())


if __name__ == "__main__":
    main()
