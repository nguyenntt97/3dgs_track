#!/usr/bin/env python3
"""Build the training folder of one candidate.  python make_scene.py ROOM ID --cams colmap|dmap --points colmap|dmap|both|omega|ggpt [--low]

Writes data/geometry_pipeline/scenes/<room>/<ID>/. Dense points are thinned to one per 2 cm cell, and cells with fewer than three points are
dropped. --low adds the 30 real low photos (F2). Held-out photos are never used.
"""

import argparse

import numpy as np
import open3d as o3d
import pycolmap

from align import dmap
from common import DATA, RH, views
from scene.dataset_readers import fetchPly, storePly

a = argparse.ArgumentParser()
a.add_argument("room"), a.add_argument("id"), a.add_argument("--cams", required=True), a.add_argument("--points", required=True), a.add_argument("--low", action="store_true")
a = a.parse_args()
dst, V = DATA / "scenes" / a.room / a.id, views(a.room, *(["train", "low30"] if a.low else ["train"]))
s = dst / "sparse/0"
s.mkdir(parents=True, exist_ok=True)
if not (dst / "images").exists():
    (dst / "images").symlink_to((RH / "scenes" / a.room / "images").resolve())
cams = dmap(a.room, points=False)[0] if a.cams == "dmap" else {}
ct, it = [], []
for i, (k, v) in enumerate(sorted(V.items()), 1):
    c = cams.get(k) if a.cams == "dmap" and v["role"] == "train" else np.array(v["c2w"])
    if c is None:
        continue                                   # DMap could not place this photo, so this candidate does not have it
    w = np.linalg.inv(c)
    q = pycolmap.Rotation3d(w[:3, :3]).quat
    ct.append(f"{i} PINHOLE {v['w']} {v['h']} {v['fx']} {v['fy']} {v['w'] / 2} {v['h'] / 2}")
    it.append(" ".join(map(str, [i, q[3], q[0], q[1], q[2], *w[:3, 3], i, f"{k}.png"])) + "\n")
(s / "cameras.txt").write_text("\n".join(ct) + "\n")
(s / "images.txt").write_text("\n".join(it) + "\n")


def thin(x, c, cell=0.02, least=3):
    i, first, n = np.unique(np.floor(x / cell).astype(np.int64), axis=0, return_index=True, return_counts=True)
    return x[first[n >= least]], c[first[n >= least]]


base = fetchPly(str(RH / "scenes" / a.room / "base/sparse/0/points3D.ply"))
sets = []
if a.points in ("colmap", "both"):
    sets.append((base.points, (base.colors * 255).round()))
if a.points in ("dmap", "both"):
    sets.append(thin(*dmap(a.room)[1:3]))
if a.points in ("omega", "ggpt"):
    p = o3d.io.read_point_cloud(str(DATA / a.points / f"{a.room}.ply"))   # already in the room's frame
    sets.append(thin(np.asarray(p.points), (np.asarray(p.colors) * 255).round()))
x, c = (np.concatenate(t) for t in zip(*sets))
storePly(str(s / "points3D.ply"), x, c)
print(a.room, a.id, f"{len(ct)} of {len(V)} photos, {len(x)} starting points (COLMAP has {len(base.points)})")
