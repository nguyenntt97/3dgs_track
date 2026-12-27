"""DMap's cameras and points, moved into the room's frame by one similarity fit of the camera centres (this only sets origin, turn and scale)."""

import numpy as np
import open3d as o3d

from common import DATA, views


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


def dmap(room, points=True):
    """{photo: c2w}, points, colours, and the scale that turns DMap's depth maps into metres."""
    d = DATA / "dmap" / room
    z, V = np.load(d / "poses.npz"), views(room)
    names = [str(k)[:-4] for k in z["names"]]
    w = z["world_from_cam"]
    Rw, c = w[:, :9].reshape(-1, 3, 3), w[:, 9:]
    q, R, t = fit(c, np.array([V[k]["c2w"] for k in names])[:, :3, 3])
    cams = {}
    for i, k in enumerate(names):
        cams[k] = np.eye(4)
        cams[k][:3, :3], cams[k][:3, 3] = R @ Rw[i], q * R @ c[i] + t
    if not points:
        return cams, None, None, q
    p = o3d.io.read_point_cloud(str(d / "points.ply"))
    return cams, q * np.asarray(p.points) @ R.T + t, (np.asarray(p.colors) * 255).round().astype(np.uint8), q
