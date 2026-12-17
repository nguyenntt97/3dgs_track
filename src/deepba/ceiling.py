"""Upper bound on RRA/RTA/AUC set by the matches alone: share of image pairs in the same connected component."""
import sys
from pathlib import Path

import numpy as np

from data import components, load_scene

d = Path(__file__).resolve().parents[2] / "data/co3dv2/matches" / (sys.argv[1] if len(sys.argv) > 1 else "test")
r = {}
for f in sorted(d.glob("*.npz")):
    if f.name.endswith(".tmp.npz"):
        continue
    s = load_scene(f); n = len(s["R"]); c = components(n, s["pairs"]); i, j = np.triu_indices(n, 1); r[f.stem] = (c[i] == c[j]).mean()
v = np.array(list(r.values()))
print(f"{len(v)} scenes: ceiling {100 * v.mean():.1f} %, fully connected {100 * (v == 1).mean():.0f} % of scenes")
print("worst:", sorted((round(x, 2), k) for k, x in r.items())[:8])
