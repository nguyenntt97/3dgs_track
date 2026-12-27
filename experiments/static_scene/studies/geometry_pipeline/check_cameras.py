#!/usr/bin/env python3
"""DMap's cameras from all training photos against COLMAP's.  python check_cameras.py   (CPU)"""

import numpy as np

from align import dmap
from common import DATA, ROOMS, views

for r in ROOMS:
    if not (DATA / "dmap" / r / "poses.npz").exists():
        continue
    cams, _, _, _ = dmap(r, points=False)
    V = views(r, "train")
    a, b = np.array([cams[k] for k in cams]), np.array([V[k]["c2w"] for k in cams])
    e = 100 * np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)
    q = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", a[:, :3, :3], b[:, :3, :3]) - 1) / 2, -1, 1)))
    print(f"{r:13s} placed {len(cams)} of {len(V)} | position median {np.median(e):.2f} cm, 90% {np.percentile(e, 90):.2f}, worst {e.max():.1f}, over 5 cm {np.sum(e > 5)} | "
          f"rotation median {np.median(q):.3f} deg, 90% {np.percentile(q, 90):.3f} | spots without any photo {len({v['spot'] for v in V.values()} - {V[k]['spot'] for k in cams})}")
