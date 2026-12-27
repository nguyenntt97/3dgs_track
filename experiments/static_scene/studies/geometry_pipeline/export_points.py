#!/usr/bin/env python3
"""Starting points for B4 and B5 in the room's frame, from the 48-photo trials.  python export_points.py ROOM   (env radegs, CPU)

omega  VGGT-Omega's depth with COLMAP's cameras: one scale per photo from the COLMAP points it sees, least certain fifth dropped
ggpt   GGPT's final points (its own cameras), moved by one similarity fit of the camera centres
"""

import sys

import numpy as np
import open3d as o3d

from align import fit
from common import DATA, RH, photo, views

room, V = sys.argv[1], views(sys.argv[1])


def save(kind, x, c):
    (DATA / kind).mkdir(exist_ok=True)
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x))
    p.colors = o3d.utility.Vector3dVector(c / 255.0)
    o3d.io.write_point_cloud(str(DATA / kind / f"{room}.ply"), p)
    print(room, kind, len(x), "points")


init = np.asarray(o3d.io.read_point_cloud(str(RH / "scenes" / room / "base/sparse/0/points3D.ply")).points)
z = np.load(DATA / f"{room}_omega48.npz")
dep, cf = z["depth"].astype(float), z["conf"].astype(float)
H, W = dep.shape[1:]
y, x = np.mgrid[0:H, 0:W]
X, C = [], []
for i, k in enumerate(map(str, z["names"])):
    v, c = V[k], np.array(V[k]["c2w"])
    a = (init - c[:3, 3]) @ c[:3, :3]
    a = a[a[:, 2] > 0.1]
    u = np.c_[v["fx"] * a[:, 0] / a[:, 2] + v["w"] / 2, v["fy"] * a[:, 1] / a[:, 2] + v["h"] / 2]
    ok = (u > 0).all(1) & (u[:, 0] < v["w"]) & (u[:, 1] < v["h"])
    r = a[ok, 2] / dep[i][(u[ok, 1] / v["h"] * H).astype(int), (u[ok, 0] / v["w"] * W).astype(int)]
    s = np.median(r)
    for _ in range(5):                                     # hidden points give wrong ratios, so keep to the main group
        s = np.median(r[np.abs(np.log(r / s)) < 0.1]) if (np.abs(np.log(r / s)) < 0.1).any() else s
    d = dep[i] * s
    m = cf[i] > np.quantile(cf[i], 0.2)
    px, py = (x + 0.5) / W * v["w"], (y + 0.5) / H * v["h"]
    X.append(np.stack([(px - v["w"] / 2) / v["fx"] * d, (py - v["h"] / 2) / v["fy"] * d, d], -1)[m] @ c[:3, :3].T + c[:3, 3])
    C.append(photo(room, k)[py.astype(int), px.astype(int)][m])
save("omega", np.concatenate(X), np.concatenate(C))
z = np.load(DATA / f"{room}_ggpt48.npz")
names, w2c = [str(k) for k in z["names"]], z["w2c"]
centre = -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])
q, R, t = fit(centre, np.array([V[k]["c2w"] for k in names])[:, :3, 3])
save("ggpt", q * z["net"].astype(float) @ R.T + t, z["net_rgb"].astype(float))
