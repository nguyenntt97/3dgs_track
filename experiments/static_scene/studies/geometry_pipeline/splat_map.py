"""Splat-Nav map: which floor cells can a person or robot use, read directly from the Gaussians.

Follows Splat-Nav (https://chengine.github.io/splatnav/, MIT): every Gaussian is a solid ellipsoid at one standard deviation, put in a grid,
and routes are searched on that grid. Changed for a floor: only 0.1 to 1.8 m above it, flattened to 2D, and faint Gaussians are left out,
because Splat-Nav ignores opacity. The same grid is made from the mesh, as the reference. All rooms have +y up; the floor is a
plane y = a x + b z + c, because one of them slopes by 8 cm.
"""

import numpy as np
import torch
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

CELL, BAND = 0.05, (0.1, 1.8)
OPACITY, LAYERS = 0.5, 1   # a Gaussian counts from this opacity; a column is blocked from this many filled 5 cm cells. Set once by calibrate_map.py


def rotation(q):
    w, x, y, z = (q / q.norm(dim=1, keepdim=True)).T
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


class Grid:
    def __init__(self, lo, hi, floor):
        self.lo, self.floor = np.array([lo[0], BAND[0], lo[2]]), np.asarray(floor, float)
        self.n = np.ceil([(hi[0] - lo[0]) / CELL, (BAND[1] - BAND[0]) / CELL - 1e-6, (hi[2] - lo[2]) / CELL]).astype(int)

    def cells(self, xz):
        return np.floor((np.asarray(xz) - self.lo[[0, 2]]) / CELL).astype(int)

    def above(self, x):
        """The same points with their height counted from the floor."""
        f = torch.tensor(self.floor, dtype=x.dtype, device=x.device)
        return torch.stack([x[..., 0], x[..., 1] - f[0] * x[..., 0] - f[1] * x[..., 2] - f[2], x[..., 2]], -1)

    def count(self, x):
        """How many of the given points fall in each 3D cell (torch or numpy input)."""
        x = self.above(torch.as_tensor(x))
        i = torch.floor((x - torch.tensor(self.lo, dtype=x.dtype, device=x.device)) / CELL).long()
        n = torch.tensor(self.n, device=x.device)
        i = i[((i >= 0) & (i < n)).all(1)]
        return torch.bincount((i[:, 0] * n[1] + i[:, 1]) * n[2] + i[:, 2], minlength=int(n.prod())).reshape(*self.n.tolist())


@torch.no_grad()
def fill(grid, xyz, rot, scale, opacity, min_opacity=None):
    """3D cells touched by the one-sigma ellipsoids. Large ones are covered by points on the plane of their two longest axes, 2.5 cm apart."""
    k = opacity.flatten() >= (OPACITY if min_opacity is None else min_opacity)
    h = grid.above(xyz)[:, 1]
    k &= (h > -1) & (h < BAND[1] + 1)
    s, order = scale[k].sort(1, descending=True)
    R = rotation(rot[k])
    a, b = (torch.gather(R, 2, order[:, None, i : i + 1].expand(-1, 3, 1))[..., 0] * s[:, i : i + 1] for i in (0, 1))
    x, total = xyz[k], torch.zeros(tuple(grid.n.tolist()), dtype=torch.long, device=xyz.device)
    m = torch.ceil(s[:, 0] / (CELL / 2)).clamp(0, 60).long()
    for r in m.unique().tolist():
        j = (m == r).nonzero()[:, 0]
        u = torch.linspace(-1, 1, 2 * r + 1, device=x.device)
        uv = torch.cartesian_prod(u, u)
        uv = uv[(uv ** 2).sum(1) <= 1.0001]
        for c in j.split(max(1, 20_000_000 // len(uv))):
            total += grid.count((x[c, None] + uv[None, :, :1] * a[c, None] + uv[None, :, 1:] * b[c, None]).reshape(-1, 3))
    return total > 0


def flatten(filled, layers=None):
    return (filled.sum(1) >= (LAYERS if layers is None else layers)).cpu().numpy()


def clearance(blocked):
    """Distance in metres from every free cell to the nearest blocked one."""
    return ndi.distance_transform_edt(~blocked) * CELL


def graph(ok):
    n, idx = ok.size, np.arange(ok.size).reshape(ok.shape)
    I, J, W = [], [], []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = (slice(0, ok.shape[0] - dx), slice(max(0, -dy), ok.shape[1] - max(0, dy)))
        b = (slice(dx, None), slice(max(0, dy), ok.shape[1] + min(0, dy)))
        k = ok[a] & ok[b]
        I.append(idx[a][k]), J.append(idx[b][k]), W.append(np.full(k.sum(), CELL * np.hypot(dx, dy)))
    return coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr()


def routes(ok, pairs):
    """Shortest route for each (start, goal) pair of cells, or None. ok: cells the centre of the robot may use."""
    g, out = graph(ok), [None] * len(pairs)
    f = lambda c: c[0] * ok.shape[1] + c[1]  # noqa: E731
    start = {}
    for i, (a, b) in enumerate(pairs):
        if ok[tuple(a)] and ok[tuple(b)]:
            start.setdefault(f(a), []).append((i, f(b)))
    for s, goals in start.items():
        d, prev = dijkstra(g, directed=False, indices=s, return_predecessors=True)
        for i, t in goals:
            if np.isfinite(d[t]):
                p = [t]
                while p[-1] != s:
                    p.append(prev[p[-1]])
                out[i] = np.stack(np.unravel_index(p[::-1], ok.shape), 1)
    return out
