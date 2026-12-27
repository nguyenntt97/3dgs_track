#!/usr/bin/env python3
"""Trial: can VGGT-Omega replace COLMAP's cameras or starting points?  python trial_omega.py ROOM N_PHOTOS   (env dmap)

Input: N head-height training photos of a robot_height_views room, evenly spaced. Low and held-out photos are never used.
Writes data/geometry_pipeline/<room>_omega<N>.npz: names, w2c, K, depth, conf (network scale).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[3])  # folder that holds the vggt_omega package
from vggt_omega.models import VGGTOmega  # noqa: E402
from vggt_omega.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt_omega.utils.pose_enc import encoding_to_camera  # noqa: E402

room, n = sys.argv[1], int(sys.argv[2])
S = ROOT / "data/robot_height_views/scenes" / room
V = json.loads((S / "views.json").read_text())
tr = sorted((k for k, v in V.items() if v["role"] == "train"), key=lambda k: (V[k]["spot"], V[k]["rig"]))
names = [tr[i] for i in np.linspace(0, len(tr) - 1, n).round().astype(int)]
m = VGGTOmega().eval()
m.load_state_dict(torch.load(ROOT / "data/geometry_pipeline/weights/vggt_omega_1b_512.pt", map_location="cpu"))
m = m.cuda()
x = load_and_preprocess_images([str(S / "images" / f"{k}.png") for k in names], image_resolution=512).cuda()
torch.cuda.synchronize()
t = time.time()
with torch.inference_mode():
    p = m(x)
torch.cuda.synchronize()
dt = time.time() - t
E, K = encoding_to_camera(p["pose_enc"], p["images"].shape[-2:])
c = lambda a: a.float().cpu().numpy()  # noqa: E731
np.savez(ROOT / f"data/geometry_pipeline/{room}_omega{n}.npz", names=names, w2c=c(E[0]), K=c(K[0]), depth=c(p["depth"][0]).squeeze(-1).astype(np.float16),
         conf=c(p["depth_conf"][0]).astype(np.float16), seconds=dt)
print(room, n, tuple(x.shape), f"{dt:.1f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
