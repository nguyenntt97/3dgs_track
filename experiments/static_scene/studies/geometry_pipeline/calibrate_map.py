#!/usr/bin/env python3
"""Choose the two settings of splat_map.py once, on the pilot room's reference model (seed 0).  python calibrate_map.py [ROOM MODEL_PLY]

Prints how well the free floor agrees with the mesh for each opacity limit and column limit. The chosen values are used for every candidate and room.
"""

import sys

import numpy as np

from common import DATA, RH, load
from splat_map import Grid, fill, flatten

room, ply = (sys.argv[1:] + ["office_view2", str(RH / "models/office_view2/base_s0/point_cloud/iteration_30000/point_cloud.ply")])[:2] if len(sys.argv) < 3 else sys.argv[1:3]
z, g = np.load(DATA / "reference" / f"{room}.npz"), load(ply)
grid = Grid(z["lo"], z["hi"], z["floor"])
s, o = g.get_scaling_n_opacity_with_3D_filter
print("opacity limit | filled cells per column: IoU of free floor, phantom share, missing share")
for t in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
    f = fill(grid, g.get_xyz.detach(), g.get_rotation.detach(), s.detach(), o.detach(), t)
    row = []
    for m in (1, 2, 3, 5):
        b = flatten(f, m)
        fr, nr = z["free"], z["near"]
        row.append(f"{m}: {(fr & ~b).sum() / ((fr | nr) & (fr | ~b)).sum():.3f} {b[fr].mean():.3f} {(~b)[nr].mean():.3f}")
    print(f"{t:4.2f} | " + " | ".join(row))
