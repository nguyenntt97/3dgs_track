#!/usr/bin/env python3
"""C2 and D2: RaDe-GS training guided by DMap's depth of the training photos.  GUIDE=depth|prune|depth,prune python train_guided.py SEED <train.py args>

depth (C2)  L1 on inverse depth, weight falling from 1 to 0.01 over the run, as in the official 3DGS code for depth guidance. Pixels next to a depth
            jump are left out.
prune (D2)  at steps 15000, 20000 and 25000, removes Gaussians that lie more than 5 cm and 5% in front of DMap's surface in at least three training
            photos, and in more photos than those where they lie on it.
DMap's depth needs no low or held-out photo. Runs third_party/RaDe-GS/train.py unchanged on disk; lines are replaced in memory.
The room is the folder above the scene folder.
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from align import dmap
from common import DATA, ROOT

import utils.general_utils as gu  # noqa: E402

GUIDES = os.environ["GUIDE"].split(",")
assert set(GUIDES) <= {"depth", "prune"}
seed, src_dir = int(sys.argv.pop(1)), Path(sys.argv[sys.argv.index("-s") + 1])
room, upstream = src_dir.parent.name, gu.safe_state


def safe_state(silent):
    upstream(silent)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


gu.safe_state = safe_state


class Guide:
    def __init__(self):
        cams, _, _, q = dmap(room, points=False)
        self.d = {k: torch.tensor(q * np.load(DATA / "dmap" / room / "depth" / f"{k}.png.npy"), dtype=torch.float32, device="cuda")[None, None] for k in cams}
        self.always = "depth" in GUIDES

    def loss(self, cam, pkg, it):
        d = self.d.get(cam.image_name)
        if d is None or "depth" not in GUIDES:
            return 0.0
        z = pkg["expected_depth"].reshape(1, 1, cam.image_height, cam.image_width)
        flat = (F.max_pool2d(d, 3, 1, 1) < 1.05 * -F.max_pool2d(-d, 3, 1, 1)).float()
        t, m = F.interpolate(d, z.shape[2:], mode="bilinear", align_corners=False), F.interpolate(flat, z.shape[2:], mode="nearest") > 0
        m = m & (z > 0.05) & (t > 0.05)
        return 0.01 ** (it / 30000) * ((1 / z.clamp(min=0.05) - 1 / t.clamp(min=0.05)).abs() * m).mean()

    @torch.no_grad()
    def prune(self, g, cameras, it):
        if "prune" not in GUIDES or it not in (15000, 20000, 25000):
            return
        x, front, on = g.get_xyz, 0, 0
        for cam in cameras:
            d = self.d.get(cam.image_name)
            if d is None:
                continue
            p = x @ cam.world_view_transform[:3, :3] + cam.world_view_transform[3, :3]
            z = p[:, 2]
            u = torch.stack([cam.Fx * p[:, 0] / z / (cam.image_width / 2), cam.Fy * p[:, 1] / z / (cam.image_height / 2)], -1)
            seen = (z > 0.05) & (u.abs() < 1).all(1)
            lo = -F.max_pool2d(-d, 3, 1, 1)                   # nearest surface around the pixel, so edges are not cut
            t = F.grid_sample(lo, u[None, None], align_corners=False)[0, 0, 0]
            hi = F.grid_sample(F.max_pool2d(d, 3, 1, 1), u[None, None], align_corners=False)[0, 0, 0]
            front = front + (seen & (z < t - (0.05 * t).clamp(min=0.05))).int()
            on = on + (seen & (z > t - (0.05 * t).clamp(min=0.05)) & (z < hi + 0.05)).int()
        bad = (front >= 3) & (front > on)
        g.prune_points(bad)
        g.compute_3D_filter(cameras=cameras)
        torch.cuda.empty_cache()
        print(f"\n[ITER {it}] pruned {int(bad.sum())} of {len(bad)} Gaussians", flush=True)


src = (ROOT / "third_party/RaDe-GS/train.py").read_text()
for a, b in (
    ("require_depth=reg_kick_on,", "require_depth=reg_kick_on or GUIDE.always,"),
    ("        loss.backward()\n", "        loss = loss + GUIDE.loss(viewpoint_cam, render_pkg, iteration)\n        loss.backward()\n"),
    ("            # Optimizer step\n", "            GUIDE.prune(gaussians, trainCameras, iteration)\n            # Optimizer step\n"),
):
    assert src.count(a) == 1, a
    src = src.replace(a, b)
sys.argv[0] = "train.py"
exec(compile(src, "train.py", "exec"), {"__name__": "__main__", "GUIDE": Guide()})
