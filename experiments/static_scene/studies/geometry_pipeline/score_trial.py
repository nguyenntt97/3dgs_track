#!/usr/bin/env python3
"""Score cameras and points of the trials against the dataset's COLMAP cameras and its mesh.  python score_trial.py ROOM N...   (env radegs, CPU)

Each result is moved into the room's frame by one similarity fit of the camera centres. Then:
  cameras   median and 90th percentile of the centre error (cm) and rotation error (degrees)
  accuracy  share of points within 5 cm of the mesh, and the median distance
  coverage  share of the surface seen by the training photos that has a point within 5 cm; "gaps" is the part of it that is more than
            10 cm from every COLMAP starting point, where our models had most wrong depth
The mesh is used for scoring only. COLMAP's cameras are the reference, so they have no error here by definition.
"""

import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[4]
room, D, rng = sys.argv[1], ROOT / "data/geometry_pipeline", np.random.default_rng(0)
S = ROOT / "data/robot_height_views/scenes" / room
V = json.loads((S / "views.json").read_text())
mesh = o3d.t.io.read_triangle_mesh(str(ROOT / "data/robot_height_views/eyeful" / room / "mesh.obj"))
sc = o3d.t.geometry.RaycastingScene()
sc.add_triangles(o3d.core.Tensor(mesh.vertex.positions.numpy().astype(np.float32)), o3d.core.Tensor(mesh.triangle.indices.numpy().astype(np.uint32)))
dist = lambda x: sc.compute_distance(o3d.core.Tensor(x.astype(np.float32))).numpy()  # noqa: E731


def surface(names, per=1500):
    out = []
    for k in names:
        v = V[k]
        c = np.array(v["c2w"])
        u = np.c_[rng.uniform(0, v["w"], per), rng.uniform(0, v["h"], per)]
        d = np.c_[(u[:, 0] - v["w"] / 2) / v["fx"], (u[:, 1] - v["h"] / 2) / v["fy"], np.ones(per)] @ c[:3, :3].T
        t = sc.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(c[:3, 3], d.shape), d].astype(np.float32)))["t_hit"].numpy()
        ok = np.isfinite(t)
        out.append(c[:3, 3] + d[ok] * t[ok, None])
    return np.concatenate(out)


def fit(a, b):
    """Similarity from a to b; refitted without the worst fifth, so a few wrong cameras do not spoil it."""
    k = np.arange(len(a))
    for _ in range(5):
        ma, mb = a[k].mean(0), b[k].mean(0)
        U, s, Vt = np.linalg.svd((b[k] - mb).T @ (a[k] - ma))
        E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ E @ Vt
        q = (s * np.diag(E)).sum() / ((a[k] - ma) ** 2).sum()
        t = mb - q * R @ ma
        k = np.argsort(np.linalg.norm(q * a @ R.T + t - b, axis=1))[: int(0.8 * len(a))]
    return q, R, t


init = np.asarray(o3d.io.read_point_cloud(str(S / "base/sparse/0/points3D.ply")).points)
T0 = cKDTree(init)


def cams(name, names, c2w):
    ref = np.array([V[k]["c2w"] for k in names])
    q, R, t = fit(c2w[:, :3, 3], ref[:, :3, 3])
    e = 100 * np.linalg.norm(q * c2w[:, :3, 3] @ R.T + t - ref[:, :3, 3], axis=1)
    r = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R @ c2w[:, :3, :3], ref[:, :3, :3]) - 1) / 2, -1, 1)))
    print(f"{name:26s} cameras {len(names):3d} | centre {np.median(e):6.1f} cm, 90% {np.percentile(e, 90):6.1f} | rotation {np.median(r):5.2f} deg, 90% {np.percentile(r, 90):5.2f}")
    return q, R, t


def points(name, p, surf, gap):
    p = p[np.isfinite(p).all(1)]
    p = p[np.unique(np.floor(p / 0.01).astype(np.int64), axis=0, return_index=True)[1]]
    d, near = dist(p[rng.permutation(len(p))[:300000]]), cKDTree(p).query(surf)[0] < 0.05
    print(f"{name:26s} points {len(p):8d} | within 5 cm of mesh {np.mean(d < 0.05):6.1%}, median {100 * np.median(d):5.1f} cm | surface covered {near.mean():6.1%}, gaps covered {near[gap].mean():6.1%}")


for n in map(int, sys.argv[2:]):
    z = np.load(D / f"{room}_omega{n}.npz")
    names = [str(k) for k in z["names"]]
    surf = surface(names)
    gap = T0.query(surf)[0] > 0.10
    print(f"\n## {room}, {n} photos; {gap.mean():.1%} of their surface is a gap (COLMAP points come from the full photo set)")
    points("COLMAP (current start)", init, surf, gap)
    c2w = np.linalg.inv(np.concatenate([z["w2c"][:, :3, :4], np.broadcast_to([0, 0, 0, 1.0], (n, 1, 4))], 1))
    q, R, t = cams("VGGT-Omega", names, c2w)
    dep, cf = z["depth"].astype(float), z["conf"].astype(float)
    H, W = dep.shape[1:]
    y, x = np.mgrid[0:H:3, 0:W:3]
    keep = cf[:, ::3, ::3] > np.quantile(cf[:, ::3, ::3], 0.2)
    own, mixed, scales = [], [], []
    for i, k in enumerate(names):
        zz, K = dep[i, ::3, ::3], z["K"][i]
        pc = np.stack([(x + 0.5 - K[0, 2]) / K[0, 0] * zz, (y + 0.5 - K[1, 2]) / K[1, 1] * zz, zz], -1)[keep[i]]
        own.append(q * (pc @ c2w[i, :3, :3].T + c2w[i, :3, 3]) @ R.T + t)
        # COLMAP cameras: each photo's depth gets one scale from the COLMAP points it sees
        v, c = V[k], np.array(V[k]["c2w"])
        a = (init - c[:3, 3]) @ c[:3, :3]
        a = a[a[:, 2] > 0.1]
        u = np.c_[v["fx"] * a[:, 0] / a[:, 2] + v["w"] / 2, v["fy"] * a[:, 1] / a[:, 2] + v["h"] / 2]
        ok = (u > 0).all(1) & (u[:, 0] < v["w"]) & (u[:, 1] < v["h"])
        r = a[ok, 2] / dep[i][(u[ok, 1] / v["h"] * H).astype(int), (u[ok, 0] / v["w"] * W).astype(int)]
        r = r[np.abs(np.log(r / q)) < 0.4]
        if len(r) < 50:
            continue
        s = np.median(r)
        for _ in range(3):
            s = np.median(r[np.abs(np.log(r / s)) < 0.1]) if (np.abs(np.log(r / s)) < 0.1).any() else s
        scales.append(s / q)
        zc = zz * s
        pm = np.stack([((x + 0.5) / W * v["w"] - v["w"] / 2) / v["fx"] * zc, ((y + 0.5) / H * v["h"] - v["h"] / 2) / v["fy"] * zc, zc], -1)[keep[i]]
        mixed.append(pm @ c[:3, :3].T + c[:3, 3])
    points("  own cameras", np.concatenate(own), surf, gap)
    points("  COLMAP cameras", np.concatenate(mixed), surf, gap)
    print(f"    photos used {len(mixed)}, scale against the global fit: 5 to 95% {np.percentile(scales, 5):.2f} to {np.percentile(scales, 95):.2f}")
    f = D / f"{room}_dmap{n}"
    if (f / "poses.npz").exists():
        z = np.load(f / "poses.npz")
        w = np.concatenate([z["world_from_cam"][:, :9].reshape(-1, 3, 3), z["world_from_cam"][:, 9:, None]], 2)  # rotation first, then position
        q, R, t = cams("DMap", [str(k)[:-4] for k in z["names"]], w)
        points("  own cameras", q * np.asarray(o3d.io.read_point_cloud(str(f / "points.ply")).points) @ R.T + t, surf, gap)
    f = D / f"{room}_ggpt{n}.npz"
    if f.exists():
        z = np.load(f)
        c2w = np.linalg.inv(np.concatenate([z["w2c"], np.broadcast_to([0, 0, 0, 1.0], (n, 1, 4))], 1))
        q, R, t = cams("GGPT, bundle adjustment", [str(k) for k in z["names"]], c2w)
        points("  triangulated points", q * z["sfm"] @ R.T + t, surf, gap)
        points("  after its network", q * z["net"] @ R.T + t, surf, gap)
