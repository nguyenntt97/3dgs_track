#!/usr/bin/env python3
"""Quest views with and without the GoPro, at equal visits per training image (seed 0 only)."""
from pathlib import Path

import pandas as pd
from ba_blocks import paired_ci

O = Path("outputs/preprocessing_benchmark")
F = {"Q": O / "levelC/Q_s0.csv", "V1": O / "levelC/V1_s0.csv", "Q20k": O / "levelC_controls/Q20k_s0.csv", "V145k": O / "levelC_controls/V145k_s0.csv"}
d = pd.concat([pd.read_csv(p).assign(variant=v) for v, p in F.items()])
rows = []
for cam, x in (("quest", d[d.stream != "gopro"]), ("gopro", d[d.stream == "gopro"])):
    for split, y in x.groupby("split"):
        for label, a, b in (("same iterations", "Q", "V1"), ("equal visits, short", "Q20k", "V1"), ("equal visits, long", "Q", "V145k"), ("longer training", "V1", "V145k")):
            if not {a, b} <= set(y.variant):
                continue
            for m in ("fixed_psnr", "fixed_lpips"):
                lo, hi = paired_ci(y, a, b, m)
                q = y.groupby("variant")[m].mean()
                rows.append(dict(camera=cam, split=split, comparison=label, metric=m, a=a, b=b, value_a=q[a], value_b=q[b], b_minus_a=q[b] - q[a], lo=lo, hi=hi))
r = pd.DataFrame(rows)
r.to_csv(O / "levelC_controls_summary.csv", index=False)
print(r.round(3).to_string(index=False))
