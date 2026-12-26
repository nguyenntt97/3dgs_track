#!/usr/bin/env python3
"""Ablation table: every variant against the current Quest-only model Q (paired by image, intervals over 5 s blocks of time)."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "experiments/static_scene/studies/preprocessing_benchmark"))
from ba_blocks import paired_ci  # noqa: E402

O = ROOT / "outputs/quest_refinement"
f = [(p, *re.fullmatch(r"(\w+)_s(\d)", p.stem).groups()) for p in sorted((O / "scores").glob("*_s?.csv"))]
d = pd.concat([pd.read_csv(p).assign(variant=v, seed=int(s)) for p, v, s in f])
order = [v for v in ("Q", "R", "F", "D", "P", "RF", "RFD") if v in set(d.variant)]
M = ["scene_psnr", "scene_ssim", "scene_lpips", "own_psnr", "own_ssim", "own_lpips"]
per = d.groupby(["split", "variant", "seed"])[M + ["shift_deg", "shift_mm"]].mean()
rows = []
for sp in ("interleaved", "block"):
    x = d[d.split == sp]
    for v in order:
        for m in M:
            q, w = per.loc[(sp, "Q")][m], per.loc[(sp, v)][m]
            r = dict(split=sp, variant=v, metric=m, seeds=len(w), mean=w.mean(), seed_sd=w.std())
            if v != "Q":
                k = sorted(set(q.index) & set(w.index))
                y = x[x.seed.isin(k)]
                lo, hi = paired_ci(y, "Q", v, m)
                gain = w[k].mean() - q[k].mean()
                sd = max(w.std(), q.std())
                sign = -1 if "lpips" in m else 1
                r.update(minus_q=gain, lo=lo, hi=hi, adopt=bool(sign * gain > 2 * sd and min(sign * lo, sign * hi) > 0) if len(w) > 2 else None)
            rows.append(r)
r = pd.DataFrame(rows)
r.to_csv(O / "ablation.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 200)
print(r[r.metric.isin(["scene_psnr", "own_psnr", "scene_lpips", "scene_ssim"])].round(4).to_string(index=False))
print(per.groupby(level=[0, 1])[["shift_deg", "shift_mm"]].mean().round(4).to_string())
print({f"{v}_{s}": json.loads(p.with_suffix(".json").read_text())["n_gaussians"] for p, v, s in f if p.with_suffix(".json").exists()})
