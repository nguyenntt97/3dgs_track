#!/usr/bin/env python3
"""Continue a base model for 10,000 steps with extra images.  python continue_training.py ROOM VARIANT SEED BASE_DIR OUT_DIR

  cont      nothing added                          high30 / low30   30 real photos, drawn like any other training photo
  difix3d   low views at the training spots, rendered from the model itself and repaired by Difix. The cameras move down from head
            height in three steps, and are repaired again at each. Drawn 30% of the time with loss weight 0.3, as in the published code

Runs third_party/RaDe-GS/train.py unchanged on disk; three lines are replaced in memory. Added images get the colour and normal losses but
not the multi-view loss, in every variant. Needs the difix environment for difix3d.
"""

import json
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

from common import DATA, ROOT, photo, shoot, views

room, variant, seed, base, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
STEPS, STAGES = 10000, {1: 1 / 3, 2500: 2 / 3, 5000: 1.0, 7500: 1.0}

import scene as scene_pkg  # noqa: E402
import utils.general_utils as gu  # noqa: E402
from scene.cameras import Camera  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402

safe_state = gu.safe_state


def seeded(silent):
    safe_state(silent)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


gu.safe_state = seeded


def camera(v, c2w, image, uid):
    w2c = np.linalg.inv(np.array(c2w))
    fov = [2 * np.arctan(v[a] / 2 / v[f]) for a, f in (("w", "fx"), ("h", "fy"))]
    return Camera(colmap_id=uid, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=fov[0], FoVy=fov[1],
                  image=torch.tensor(np.array(image)).permute(2, 0, 1), gt_alpha_mask=None, image_name=f"added_{uid}", uid=uid)


def between(a, b, f):
    """Pose a fraction f of the way from a to b: straight line for the position, shortest turn for the direction."""
    from scipy.spatial.transform import Rotation as Ro
    a, b = np.array(a), np.array(b)
    m = np.eye(4)
    m[:3, :3] = (Ro.from_matrix(a[:3, :3]) * Ro.from_rotvec(f * (Ro.from_matrix(a[:3, :3]).inv() * Ro.from_matrix(b[:3, :3])).as_rotvec())).as_matrix()
    m[:3, 3] = (1 - f) * a[:3, 3] + f * b[:3, 3]
    return m


class Added:
    def __init__(self):
        self.cams, self.fix, self.log = [], None, []
        roles = dict(difix3d=("low_train", "low30"), high30=("high30",), low30=("low30",)).get(variant)
        self.todo = views(room, *roles) if roles else {}

    def start(self, sc, g):
        self.sc, self.g, self.n = sc, g, len(sc.getTrainCameras())
        if variant in ("high30", "low30"):
            self.cams = [camera(v, v["c2w"], photo(room, n), self.n + i) for i, (n, v) in enumerate(self.todo.items())]
        if variant == "difix3d":
            from difix import Difix, nearest_ref
            self.fix, self.near = Difix(), nearest_ref
            tr = [(n, v["c2w"], v["spot"]) for n, v in views(room, "train").items()]
            self.cands = [(n, c) for n, c, _ in tr]
            # each low pose starts at the head-height photo of the same spot that looks most nearly the same way
            self.first = {n: (lambda c: c[nearest_ref(v["c2w"], c)][1])([(m, c) for m, c, s in tr if s == v["spot"]]) for n, v in self.todo.items()}

    def step(self, it):
        if variant != "difix3d" or it not in STAGES:
            return
        t, new = time.time(), []
        for i, (n, v) in enumerate(self.todo.items()):
            c = between(self.first[n], v["c2w"], STAGES[it])
            ref = self.cands[self.near(c, self.cands)][0]
            r = shoot(self.g, v, c)
            x = self.fix(r, photo(room, ref))
            if i % 30 == 0:
                Image.fromarray(np.concatenate([r, x, np.asarray(Image.fromarray(photo(room, ref)).resize(r.shape[1::-1]))], 1)).save(f"{out}/stage{it}_{n}.jpg")
            new.append(camera(v, c, x, self.n + i))
        self.cams = new
        torch.cuda.empty_cache()
        self.log.append(dict(step=it, images=len(new), seconds=round(time.time() - t, 1)))

    def refill(self, sc):
        return sc.getTrainCameras().copy() + (self.cams if variant in ("high30", "low30") else [])

    def pick(self, stack, it):
        self.step(it)
        if variant == "difix3d" and random.random() < 0.3:
            return random.choice(self.cams)
        return stack.pop(random.randint(0, len(stack) - 1))

    def weight(self, cam):
        return 0.3 if variant == "difix3d" and cam.uid >= self.n else 1.0


ADD = Added()
S0, F0, A0 = scene_pkg.Scene.__init__, GaussianModel.compute_3D_filter, GaussianModel.create_app_model


def scene_init(self, args, g, **k):
    S0(self, args, g, **k)
    g.load_ply(f"{base}/point_cloud/iteration_30000/point_cloud.ply")
    g.max_radii2D = torch.zeros(g.get_xyz.shape[0], device="cuda")
    ADD.start(self, g)


scene_pkg.Scene.__init__ = scene_init
GaussianModel.compute_3D_filter = lambda self, cameras: F0(self, cameras=list(cameras) + ADD.cams)
GaussianModel.create_app_model = lambda self, n, app: A0(self, n + len(ADD.todo), app)

src = (ROOT / "third_party/RaDe-GS/train.py").read_text()
for a, b in (
    ("viewpoint_stack = scene.getTrainCameras().copy()\n        viewpoint_cam", "viewpoint_stack = ADD.refill(scene)\n        viewpoint_cam"),
    ("viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))", "ADD.pick(viewpoint_stack, iteration)"),
    ("loss.backward()", "(loss * ADD.weight(viewpoint_cam)).backward()"),
):
    assert src.count(a) == 1, a
    src = src.replace(a, b)

opts = dict(iterations=STEPS, save_iterations=STEPS, test_iterations=STEPS, checkpoint_iterations=999999, position_lr_init=1.6e-5, position_lr_final=1.6e-6,
            position_lr_max_steps=STEPS, position_lr_delay_mult=1.0, densify_from_iter=500, densify_until_iter=7000, opacity_reset_interval=999999,
            regularization_from_iter=0, use_decoupled_appearance=3)
sys.argv = ["train.py", "-s", str(DATA / "scenes" / room / "base"), "-m", out, "-r", "1"] + [str(x) for k, v in opts.items() for x in (f"--{k}", v)]
exec(compile(src, "train.py", "exec"), {"__name__": "__main__", "ADD": ADD})
json.dump(dict(variant=variant, added=len(ADD.cams), repair=ADD.log, peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1)), open(f"{out}/run.json", "w"))
