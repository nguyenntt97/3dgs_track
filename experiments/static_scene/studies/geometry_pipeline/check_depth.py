#!/usr/bin/env python3
"""Is DMap's depth of the training photos better than the trained reference model?  python check_depth.py ROOM [EVERY]   (env radegs, GPU)

Compares both with the mesh on every EVERY-th training photo, at DMap's own depth resolution and cameras, over all pixels both cover. Training photos
only, so it may guide the design of C2. Places where both agree and differ from the mesh are left out, as in disputed.py.
"""

import sys

import numpy as np
import open3d as o3d
import torch

from align import dmap
from common import DATA, RH, load, nvs, views

room, every = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
mesh = o3d.t.io.read_triangle_mesh(str(RH / "eyeful" / room / "mesh.obj"))
sc = o3d.t.geometry.RaycastingScene()
sc.add_triangles(o3d.core.Tensor(mesh.vertex.positions.numpy().astype(np.float32)), o3d.core.Tensor(mesh.triangle.indices.numpy().astype(np.uint32)))
g = load(RH / f"models/{room}/base_s0/point_cloud/iteration_30000/point_cloud.ply")
cams, _, _, q = dmap(room, points=False)
V, E, D, Z = views(room, "train"), [], [], []
for k in sorted(cams)[::every]:
    v, c = V[k], np.array(V[k]["c2w"])
    d = q * np.load(DATA / "dmap" / room / "depth" / f"{k}.png.npy").astype(float)
    h, w = d.shape
    x, y = np.meshgrid((np.arange(w) + 0.5) / w * v["w"], (np.arange(h) + 0.5) / h * v["h"])
    r = np.stack([(x - v["w"] / 2) / v["fx"], (y - v["h"] / 2) / v["fy"], np.ones_like(x)], -1) @ c[:3, :3].T
    t = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(c[:3, 3], r.shape), r], -1).astype(np.float32)))["t_hit"].numpy()
    with torch.no_grad():
        z = nvs.render(nvs.Cam(v["w"], v["h"], v["fx"], c), g, nvs.Pipe, nvs.BG, 0.0, require_depth=True)["median_depth"].squeeze().cpu().numpy()
    z = z[y.astype(int), x.astype(int)]
    ok = np.isfinite(t)
    D.append(np.where(d > 0, d, np.nan)[ok]), Z.append(z[ok]), E.append(t[ok])
D, Z, T = map(np.concatenate, (D, Z, E))
have = np.isfinite(D)
use = have & ~((np.abs(D - Z) < 0.03) & (np.abs(D - T) > 0.05) & (np.abs(Z - T) > 0.05))
bad = lambda a, m: np.mean(np.abs(a - T)[m] > 0.05)  # noqa: E731
wrong = use & (np.abs(Z - T) > 0.05)
right = use & ~wrong
print(f"{room:13s} DMap depth covers {have.mean():.1%} | more than 5 cm off the mesh: model {bad(Z, use):.1%}, DMap {bad(D, use):.1%} | where the model is wrong, DMap is right on "
      f"{1 - bad(D, wrong):.0%} | where the model is right, DMap is wrong on {bad(D, right):.1%} | median error model {100 * np.median(np.abs(Z - T)[use]):.2f} cm, DMap {100 * np.median(np.abs(D - T)[use]):.2f} cm")
