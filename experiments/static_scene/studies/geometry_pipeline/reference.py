#!/usr/bin/env python3
"""What the mesh says about the held-out views and the floor; made once per room, used for scoring only.  python reference.py ROOM   (CPU)

Writes data/geometry_pipeline/reference/<room>.npz: mesh depth of every fourth pixel of each held-out view, floor pixels, a partner view for the
agreement test with the pixels both see, and the floor map: free floor within 1.5 m of a camera spot, blocked cells, robot radius 0.2 m, 200 start and goal pairs.
"""

import sys

import numpy as np
import open3d as o3d
from scipy import ndimage as ndi

from common import DATA, RH, views
from splat_map import Grid, clearance, flatten

room, S, RADIUS, REACH, rng = sys.argv[1], 4, 0.2, 1.5, np.random.default_rng(0)
mesh = o3d.t.io.read_triangle_mesh(str(RH / "eyeful" / room / "mesh.obj"))
vert, tri = mesh.vertex.positions.numpy().astype(np.float32), mesh.triangle.indices.numpy()
sc = o3d.t.geometry.RaycastingScene()
sc.add_triangles(o3d.core.Tensor(vert), o3d.core.Tensor(tri.astype(np.uint32)))
T = vert[tri].astype(float)
cr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
area = np.linalg.norm(cr, axis=1) / 2
flat = np.abs(cr[:, 1]) > 0.97 * 2 * area
V = views(room)
cam = np.array([v["c2w"] for v in V.values()])[:, :3, 3]

# floor plane: starts at the height of the largest flat area below every camera, then fitted to the flat triangles near it
tc = T.mean(1)
k = flat & (tc[:, 1] < cam[:, 1].min() - 0.2)
H, e = np.histogram(tc[k, 1], np.arange(-0.6, cam[:, 1].min(), 0.02), weights=area[k])
floor, A = np.array([0, 0, e[H.argmax()] + 0.01]), np.c_[tc[:, 0], tc[:, 2], np.ones(len(tc))]
for tol in (0.08, 0.06, 0.04, 0.04):
    q = k & (np.abs(tc[:, 1] - A @ floor) < tol)
    w = np.sqrt(area[q])
    floor = np.linalg.lstsq(A[q] * w[:, None], tc[q, 1] * w, rcond=None)[0]
above = lambda x: x[..., 1] - floor[0] * x[..., 0] - floor[1] * x[..., 2] - floor[2]  # noqa: E731

# floor map from points spread evenly over the mesh, about 20 per cell
n = int(area.sum() / 0.05 ** 2 * 20)
t = rng.choice(len(area), n, p=area / area.sum())
u = rng.uniform(size=(n, 2))
u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
x = T[t, 0] + u[:, :1] * (T[t, 1] - T[t, 0]) + u[:, 1:] * (T[t, 2] - T[t, 0])
g = Grid(vert.min(0) - 0.5, vert.max(0) + 0.5, floor)
blocked = flatten(g.count(x) >= 3, 1)
fl = g.cells(x[flat[t] & (np.abs(above(x)) < 0.06)][:, [0, 2]])
has_floor = np.zeros_like(blocked)
has_floor[fl[:, 0], fl[:, 1]] = True
has_floor = ndi.binary_closing(has_floor, iterations=2)
free = has_floor & ~blocked
lab, _ = ndi.label(free)
c = g.cells(cam[:, [0, 2]])
ids = lab[c[:, 0], c[:, 1]]
stood = np.ones_like(free)
stood[c[:, 0], c[:, 1]] = False
free = np.isin(lab, np.unique(ids[ids > 0])) & (ndi.distance_transform_edt(stood) * 0.05 < REACH)   # floor near where the camera rig stood
near = blocked & (ndi.distance_transform_edt(~free) * 0.05 <= 0.3)   # the obstacles that bound that floor

ok = (clearance(blocked) > RADIUS) & free
lab, m = ndi.label(ok, np.ones((3, 3)))
ok = lab == 1 + np.argmax(ndi.sum(ok, lab, range(1, m + 1)))
cells = np.argwhere(ok)
pairs = []
while len(pairs) < 200:
    a, b = cells[rng.integers(len(cells), size=2)]
    if np.linalg.norm(a - b) * 0.05 >= 1.5:
        pairs.append((a, b))


def cast(v):
    c2w = np.array(v["c2w"])
    px, py = np.meshgrid(np.arange(2, v["w"], S), np.arange(2, v["h"], S))
    d = np.stack([(px + 0.5 - v["w"] / 2) / v["fx"], (py + 0.5 - v["h"] / 2) / v["fy"], np.ones_like(px, float)], -1) @ c2w[:3, :3].T
    r = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(c2w[:3, 3], d.shape), d], -1).astype(np.float32)))
    return r["t_hit"].numpy(), c2w[:3, 3] + d * np.where(np.isfinite(r["t_hit"].numpy()), r["t_hit"].numpy(), 0)[..., None], r["primitive_normals"].numpy()


test = views(room, "test_low", "test_high")
Z, P, out = {}, {}, {}
for n_, v in test.items():
    Z[n_], P[n_], nor = cast(v)
    out[f"z/{n_}"] = Z[n_].astype(np.float32)
    out[f"floor/{n_}"] = np.isfinite(Z[n_]) & (np.abs(above(P[n_])) < 0.04) & (np.abs(nor[..., 1]) > 0.97)
names, C = list(test), np.array([v["c2w"] for v in test.values()])
for i, n_ in enumerate(names):
    dist = np.linalg.norm(C[:, :3, 3] - C[i, :3, 3], axis=1)
    cand = np.flatnonzero((dist > 0.1) & (C[:, :3, 2] @ C[i, :3, 2] > np.cos(np.radians(45))))
    best = (0, None, None)
    for j in cand[np.argsort(dist[cand])[:12]]:
        w, q = np.linalg.inv(C[j]), test[names[j]]
        y = P[n_] @ w[:3, :3].T + w[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = q["fx"] * y[..., 0] / y[..., 2] + q["w"] / 2, q["fy"] * y[..., 1] / y[..., 2] + q["h"] / 2
        inside = np.isfinite(Z[n_]) & (y[..., 2] > 0.1) & (a >= 0) & (b >= 0) & (a < q["w"] - 4) & (b < q["h"] - 4)
        both = np.zeros_like(inside)
        both[inside] = np.abs(Z[names[j]][(b[inside] // S).astype(int), (a[inside] // S).astype(int)] - y[..., 2][inside]) < 0.02
        if both.mean() > best[0]:
            best = (both.mean(), names[j], both)
    if best[0] > 0.1:
        out[f"partner/{n_}"], out[f"both/{n_}"] = np.array(best[1]), best[2]
(DATA / "reference").mkdir(exist_ok=True)
np.savez_compressed(DATA / "reference" / f"{room}.npz", floor=floor, lo=vert.min(0) - 0.5, hi=vert.max(0) + 0.5, free=free, near=near, blocked=blocked, pairs=np.array(pairs),
                    radius=RADIUS, **out)
print(f"{room}: floor height {floor[2]:.3f} m, slope {100 * np.hypot(*floor[:2]):.2f}%, free floor {free.sum() * 0.0025:.1f} m2, usable by a 0.2 m robot {ok.sum() * 0.0025:.1f} m2, "
      f"camera spots on free floor {np.mean(ids > 0):.0%}, views with a partner {sum(k.startswith('partner') for k in out)} of {len(names)}")
