#!/usr/bin/env python3
"""DMap on all head-height training photos of a room, with known lens parameters.  python run_dmap.py ROOM [GPU_SHARE] [MAX_PHOTOS]   (env dmap)

Held-out, low and reserved photos are never used. Writes data/geometry_pipeline/dmap/<room>/: poses.npz, points.ply, depth/<photo>.png.npy
"""

import json
import os
import sys
import time

import numpy as np
import pycolmap
import torch
from dmap import reconstruct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
room, share, most = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.95, int(sys.argv[3]) if len(sys.argv) > 3 else 10000
torch.cuda.set_per_process_memory_fraction(share)
S, D = ROOT / "data/robot_height_views/scenes" / room, ROOT / "data/geometry_pipeline"
V = json.loads((S / "views.json").read_text())
tr = sorted((k for k, v in V.items() if v["role"] == "train"), key=lambda k: (V[k]["spot"], V[k]["rig"]))
names = [tr[i] for i in np.linspace(0, len(tr) - 1, min(most, len(tr))).round().astype(int)]
src, cal = D / "input" / f"{room}_{len(names)}", D / "input" / f"{room}_{len(names)}_calib"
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
r = reconstruct(str(src), out=str(D / "dmap" / room), weights=str(D / "weights"), config={"model": "vggt-omega"}, intrinsics=str(cal),
                overrides={"compute.attention": "sampled"})
print(room, r.summary["registered"], "of", r.summary["total"], f"registered, {time.time() - t:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
