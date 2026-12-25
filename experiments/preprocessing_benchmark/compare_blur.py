#!/usr/bin/env python3
"""Blur test: does filtering blurred GoPro frames help, or does using fewer of them? Three seeds per variant."""
import json
from pathlib import Path

import pandas as pd
from ba_blocks import paired_ci

O = Path("outputs/preprocessing_benchmark")
V = ["Q", "V1", "V3", "V5a", "V5b", "R5"]
d = pd.concat([pd.read_csv(p).assign(variant=v, seed=int(p.stem[-1])) for v in V for p in sorted((O / "levelC").glob(f"{v}_s?.csv"))])
d["camera"] = d.stream.map(lambda s: "gopro" if s == "gopro" else "quest")
per = d.groupby(["camera", "split", "variant", "seed"])[["fixed_psnr", "fixed_lpips"]].mean()
print(per.groupby(level=[0, 1, 2]).agg(["mean", "std"]).round(3).to_string())
rows = []
for (cam, split), x in d.groupby(["camera", "split"]):
    for a, b, q in (("V1", "V3", "sharpest frames"), ("V3", "V5a", "10 px limit"), ("V3", "V5b", "5 px limit"), ("V3", "R5", "random drop"),
                    ("R5", "V5b", "blur at equal count"), ("Q", "V5b", "gap to Quest only")):
        if not {a, b} <= set(x.variant):
            continue
        for m in ("fixed_psnr", "fixed_lpips"):
            p = per.loc[(cam, split)][m].unstack()
            lo, hi = paired_ci(x, a, b, m)
            rows.append(dict(camera=cam, split=split, question=q, a=a, b=b, metric=m, b_minus_a=p.loc[b].mean() - p.loc[a].mean(), lo=lo, hi=hi,
                             seed_sd=max(p.loc[a].std(), p.loc[b].std())))
r = pd.DataFrame(rows)
r.to_csv(O / "blur_test_summary.csv", index=False)
print(r.round(3).to_string(index=False))
j = pd.DataFrame([dict(variant=v, depth=json.loads(p.read_text())["depth_absrel"]) for v in V for p in (O / "levelC").glob(f"{v}_s?.json")])
print(j.groupby("variant").depth.agg(["mean", "std", "count"]).round(5))
