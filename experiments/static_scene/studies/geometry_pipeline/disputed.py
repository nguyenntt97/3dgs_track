#!/usr/bin/env python3
"""Find places where the mesh itself is wrong, and leave them out of the scores.  python disputed.py ROOM   (env radegs, GPU)

The mesh lacks some surfaces, such as a white tabletop in office_view2. A held-out pixel is disputed when two reconstructions that share no
step after the photos (RaDe-GS from COLMAP, seed 0, and DMap) agree within 3 cm and both are more than 5 cm away from the mesh. One method alone
is never enough. Disputed pixels are dropped, not relabelled, so no candidate gains or loses there. Floor cells are handled in the same way.
"""

import sys

import numpy as np
import torch
from scipy.ndimage import binary_closing
from scipy.spatial import cKDTree

from align import dmap
from common import DATA, RH, load, nvs, views
from splat_map import Grid, fill, flatten

room = sys.argv[1]
R = dict(np.load(DATA / "reference" / f"{room}.npz"))
g = load(RH / f"models/{room}/base_s0/point_cloud/iteration_30000/point_cloud.ply")
_, p, _, _ = dmap(room)
i = np.floor(p / 0.01).astype(np.int64)
p = p[np.unique(i, axis=0, return_index=True)[1]]
tree, out, share = cKDTree(p), {}, {"test_low": [], "test_high": []}
for k, v in views(room, "test_low", "test_high").items():
    with torch.no_grad():
        o = nvs.render(nvs.Cam(v["w"], v["h"], v["fx"], np.array(v["c2w"])), g, nvs.Pipe, nvs.BG, 0.0, require_depth=True)
    z, t, c = o["median_depth"].squeeze().cpu().numpy()[2::4, 2::4].astype(float), R[f"z/{k}"], np.array(v["c2w"])
    px, py = np.meshgrid(np.arange(2, v["w"], 4), np.arange(2, v["h"], 4))
    off = np.isfinite(t) & (np.abs(z - np.where(np.isfinite(t), t, 0)) > 0.05)
    x = c[:3, 3] + np.stack([(px + 0.5 - v["w"] / 2) / v["fx"] * z, (py + 0.5 - v["h"] / 2) / v["fy"] * z, z], -1)[off] @ c[:3, :3].T
    m = np.zeros_like(off)
    m[off] = tree.query(x, distance_upper_bound=0.03, workers=8)[0] < 0.03
    out[k] = binary_closing(np.pad(m, 6), iterations=4)[6:-6, 6:-6] | m   # fill small holes, about 8 cm at 2 m
    share[v["role"]].append(((out[k] & off).mean(), off.mean()))
grid = Grid(R["lo"], R["hi"], R["floor"])
s, o = g.get_scaling_n_opacity_with_3D_filter
both = flatten(fill(grid, g.get_xyz.detach(), g.get_rotation.detach(), s.detach(), o.detach())) & flatten(grid.count(p) >= 3)
out["cells"] = both & R["free"]
np.savez_compressed(DATA / "reference" / f"disputed_{room}.npz", **out)
print(room, {k: f"off the mesh {np.mean(a, 0)[1]:.1%}, of which disputed {np.sum(a, 0)[0] / np.sum(a, 0)[1]:.0%}" for k, a in share.items()},
      f"floor cells disputed {out['cells'].sum() / R['free'].sum():.2%}")
