#!/usr/bin/env python3
"""Label every held-out pixel by how the training photos saw that surface.  python labels.py ROOM   (CPU only)

2 seen: at least two training photos see it less than 70 degrees off its normal.  1 steep: seen, but not that well.
0 never: no training photo sees it.  255: the mesh has a hole there. The mesh is used for this labelling and nothing else.
"""

import sys

import numpy as np
import open3d as o3d

from common import DATA, views

room = sys.argv[1]
mesh = o3d.t.io.read_triangle_mesh(str(DATA / "eyeful" / room / "mesh.obj"))
sc = o3d.t.geometry.RaycastingScene()
sc.add_triangles(o3d.core.Tensor(mesh.vertex.positions.numpy().astype(np.float32)), o3d.core.Tensor(mesh.triangle.indices.numpy().astype(np.uint32)))


def cast(v, step):
    c2w = np.array(v["c2w"])
    x, y = np.meshgrid(np.arange(step / 2, v["w"], step), np.arange(step / 2, v["h"], step))
    d = np.stack([(x - v["w"] / 2) / v["fx"], (y - v["h"] / 2) / v["fy"], np.ones_like(x)], -1) @ c2w[:3, :3].T
    r = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(c2w[:3, 3], d.shape), d], -1).astype(np.float32)))
    return r["t_hit"].numpy(), d, r["primitive_normals"].numpy()


S = 4
train = [(np.linalg.inv(np.array(v["c2w"])), v, cast(v, S)[0]) for v in views(room, "train").values()]
out, share = {}, {"test_low": [], "test_high": []}
for n, v in views(room, "test_low", "test_high").items():
    t, d, nor = cast(v, S)
    hit = np.isfinite(t)
    p, nr = np.array(v["c2w"])[:3, 3] + d[hit] * t[hit][:, None], nor[hit]
    nr = nr / np.linalg.norm(nr, axis=1, keepdims=True)
    side = -np.sign((nr * d[hit]).sum(1))[:, None]
    near, any_ = np.zeros(len(p), int), np.zeros(len(p), int)
    for w2c, u, z in train:
        x = p @ w2c[:3, :3].T + w2c[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (u["fx"] * x[:, 0] / x[:, 2] + u["w"] / 2) / S, (u["fy"] * x[:, 1] / x[:, 2] + u["h"] / 2) / S
        k = np.flatnonzero((x[:, 2] > 0.05) & (a >= 0) & (b >= 0) & (a < z.shape[1]) & (b < z.shape[0]))
        k = k[np.abs(z[b[k].astype(int), a[k].astype(int)] - x[k, 2]) < 0.02 + 0.01 * x[k, 2]]
        ray = np.linalg.inv(w2c)[:3, 3] - p[k]
        c = (ray * nr[k] * side[k]).sum(1) / np.linalg.norm(ray, axis=1)
        any_[k] += c > 0
        near[k] += c > np.cos(np.radians(70))
    lab = np.full(t.shape, 255, np.uint8)
    lab[hit] = np.where(near >= 2, 2, np.where(any_ >= 1, 1, 0))
    out[n] = lab
    share[v["role"]].append([(lab == k).mean() for k in (2, 1, 0, 255)])
np.savez_compressed(DATA / "scenes" / room / "labels.npz", **out)
for k, s in share.items():
    print(room, k, dict(zip(("seen", "steep", "never", "mesh hole"), np.mean(s, 0).round(4).tolist())))
