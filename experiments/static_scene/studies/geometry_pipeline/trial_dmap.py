#!/usr/bin/env python3
"""Trial: DMap (VGGT-Omega + dense matching + dense bundle adjustment) on the same photos as trial_omega.py, with known lens parameters.

python trial_dmap.py ROOM N_PHOTOS   (env dmap). Writes data/geometry_pipeline/<room>_dmap<N>/: poses.npz, points.ply, timings.json
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pycolmap
from dmap import reconstruct

ROOT = Path(__file__).resolve().parents[4]
room, n = sys.argv[1], int(sys.argv[2])
S, D = ROOT / "data/robot_height_views/scenes" / room, ROOT / "data/geometry_pipeline"
V = json.loads((S / "views.json").read_text())
names = [str(k) for k in np.load(D / f"{room}_omega{n}.npz")["names"]]
src, cal = D / "input" / f"{room}_{n}", D / "input" / f"{room}_{n}_calib"
src.mkdir(parents=True, exist_ok=True)
cal.mkdir(parents=True, exist_ok=True)
rec, cams = pycolmap.Reconstruction(), {}
for i, k in enumerate(names, 1):
    if not (src / f"{k}.png").exists():
        os.symlink((S / "images" / f"{k}.png").resolve(), src / f"{k}.png")
    v = V[k]
    if v["rig"] not in cams:
        cams[v["rig"]] = len(cams) + 1
        rec.add_camera_with_trivial_rig(pycolmap.Camera(model="PINHOLE", width=v["w"], height=v["h"], params=[v["fx"], v["fy"], v["w"] / 2, v["h"] / 2], camera_id=cams[v["rig"]]))
    rec.add_image_with_trivial_frame(pycolmap.Image(name=f"{k}.png", camera_id=cams[v["rig"]], image_id=i),
                                     pycolmap.Rigid3d(pycolmap.Rotation3d(np.array([0, 0, 0, 1.0])), np.zeros(3)))
rec.write(str(cal))
t = time.time()
r = reconstruct(str(src), out=str(D / f"{room}_dmap{n}"), weights=str(D / "weights"), config={"model": "vggt-omega"}, intrinsics=str(cal),
                overrides={"compute.attention": "sampled"})
print(room, n, r.summary["registered"], "of", r.summary["total"], f"registered, {time.time() - t:.0f} s")
