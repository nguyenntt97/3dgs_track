#!/usr/bin/env python3
"""DMap's fused points of all windows as one starting cloud with exactly as many points as the headset-depth cloud."""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--dmap", type=Path, required=True)
ap.add_argument("--windows", type=Path, required=True, help="windows.json of merge_dmap.py")
ap.add_argument("--like", type=Path, required=True, help="cloud whose layout and size to copy")
ap.add_argument("--voxel", type=float, default=0.01)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
like = PlyData.read(str(a.like))["vertex"].data
box = np.stack([like[k] for k in "xyz"], 1)
lo, hi = np.percentile(box, 0.1, axis=0) - 2, np.percentile(box, 99.9, axis=0) + 2
keys, xyz, rgb = np.empty(0, np.int64), np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
for w, s in json.loads(a.windows.read_text()).items():
    v = PlyData.read(str(a.dmap / w / "points.ply"))["vertex"].data
    x = (s["s"] * np.stack([v[k] for k in "xyz"], 1).astype(np.float64) @ np.array(s["R"]).T + np.array(s["t"])).astype(np.float32)
    ok = ((x > lo) & (x < hi)).all(1)
    x, c = x[ok], np.stack([v[k] for k in ("red", "green", "blue")], 1)[ok]
    g = np.floor((x - lo) / a.voxel).astype(np.int64)
    k = (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]
    k, i = np.unique(np.concatenate([keys, k]), return_index=True)
    xyz, rgb, keys = np.concatenate([xyz, x])[i], np.concatenate([rgb, c])[i], k
n = len(xyz)
i = np.random.default_rng(0).permutation(n)[:len(like)]
out = np.zeros(len(i), like.dtype)
for j, k in enumerate("xyz"):
    out[k] = xyz[i, j]
for j, k in enumerate(("red", "green", "blue")):
    out[k] = rgb[i, j]
a.out.parent.mkdir(parents=True, exist_ok=True)
PlyData([PlyElement.describe(out, "vertex")]).write(str(a.out))
print(f"{n} voxels of {100 * a.voxel:.1f} cm, wrote {len(out)} points")
