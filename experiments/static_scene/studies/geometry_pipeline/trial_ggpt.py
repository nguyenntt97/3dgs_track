#!/usr/bin/env python3
"""GGPT on the photos of trial_omega.py, with known lens parameters.  python trial_ggpt.py ROOM N_PHOTOS   (env ggpt)

VGGT-1B, RoMa v2 matching, sparse bundle adjustment, triangulation, then the point transformer. Settings: the authors' configs/demo.yaml, with
the lens given and one camera per photo. Photos are turned by 90 degrees, because GGPT works on landscape images.
Writes data/geometry_pipeline/<room>_ggpt<N>.npz: names, w2c, points of the bundle adjustment (sfm) and of the network (net), colours.
"""

import pycolmap  # noqa: F401  (must come before spconv and torch)
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
D, room, n = ROOT / "data/geometry_pipeline", sys.argv[1], int(sys.argv[2])
C = ROOT / "data/dmap_vs_ggpt/code/ggpt"
S = ROOT / "data/robot_height_views/scenes" / room
W = (D / "weights").resolve()
sys.dont_write_bytecode = True
os.chdir(C)
sys.path[:0] = [str(C), str(C / "vggt")]
torch.set_float32_matmul_precision("highest")
upstream = torch.hub.load_state_dict_from_url
torch.hub.load_state_dict_from_url = lambda url, *a, **k: (torch.load(W / "torch_hub/checkpoints" / url.split("/")[-1], map_location="cpu", weights_only=True)
                                                            if (W / "torch_hub/checkpoints" / url.split("/")[-1]).exists() else upstream(url, *a, **k))
from vggt.models.vggt import VGGT  # noqa: E402


def local(cls, *_, **__):
    m = cls()
    m.load_state_dict(torch.load(W / "vggt_1b.pt", map_location="cpu", weights_only=True), strict=False)
    return m


VGGT.from_pretrained = classmethod(local)
from feedforward import FeedForward_Model  # noqa: E402
from ggpt.dataloader.demo_dataset import DemoDataset  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from matching import init_match_models  # noqa: E402
from sfm.run_benchmark_sfm import move_to_device  # noqa: E402
from sfm.sfm_func import run_sfm  # noqa: E402
from utils.basic import set_seed  # noqa: E402
from utils.points import aggregate_chunks  # noqa: E402

cfg = OmegaConf.load(C / "configs/demo.yaml")
cfg.ba_config.update(shared_camera=False, calibrated=True, refine_focal_length=False, camera_type="PINHOLE")
cfg.dlt_config.batch_size = 10000     # larger batches hit a solver bug on this torch; every track is solved on its own
set_seed(cfg.common_config.seed)
V = json.loads((S / "views.json").read_text())
names = [str(k) for k in np.load(D / f"{room}_omega{n}.npz")["names"]]
h, w = 518, 336                       # portrait size on GGPT's grid
im = np.stack([np.rot90(np.asarray(Image.open(S / "images" / f"{k}.png").convert("RGB").resize((728, 1120), Image.BICUBIC))) for k in names])
images = torch.from_numpy(im.copy()).float().cuda() / 255     # N, 728, 1120, 3
K = torch.zeros(n, 4, 4)
for i, k in enumerate(names):
    v = V[k]
    K[i, 0, 0], K[i, 1, 1], K[i, 0, 2], K[i, 1, 2], K[i, 2, 2], K[i, 3, 3] = v["fy"] * h / v["h"], v["fx"] * w / v["w"], h / 2 - 0.5, w / 2 - 0.5, 1, 1
t0 = time.time()
ff = FeedForward_Model(cfg.feedforward_config).cuda().eval()
with torch.no_grad():
    o = ff(images, preprocessed=False)
    assert tuple(o["images_ff"].shape[1:3]) == (w, h), o["images_ff"].shape
    del ff
    torch.cuda.empty_cache()
    s = run_sfm(images, o, init_match_models(cfg.match_config.models, device="cuda"), cfg, gt=dict(intrinsics=K))
torch.cuda.empty_cache()
t1 = time.time()
model = instantiate(cfg.ggptmodel_config).eval()
raw = torch.load(W / "model.step228000.pth", map_location="cpu", weights_only=False)
model.load_state_dict({k.replace("module.", ""): v for k, v in raw.get("model", raw).items()}, strict=True)
model = model.cuda()
data = DemoDataset(name="demo", ff_data=o, geo_data=s)
chunks, scene = data[0]
pts, conf = [], []
for ch in chunks:
    ch = move_to_device([ch], "cuda")
    with torch.no_grad():
        r = model(ch)
    pts.append(data.unnormalize_pts(ch[0], r["ff_pts_out"]).cpu()), conf.append(r["ff_pts_conf_out"].cpu())
masks = torch.stack([c["msks_in_scene"] for c in chunks]).cpu()
net, cf = aggregate_chunks(torch.cat(pts), torch.cat(conf), masks, {k: v.cpu() if torch.is_tensor(v) else v for k, v in scene.items()})[:2]
Q = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])            # camera axes after the 90 degree turn
c = lambda a: a.detach().float().cpu().numpy()  # noqa: E731
w2c = Q.T @ c(s["extrinsics"])[:, :3, :4]
keep = c(cf).reshape(net.shape[:-1]) > np.quantile(c(cf), 0.2)
m = s["point_masks"].cpu().numpy()
col = (c(o["images_ff"]) * 255).astype(np.uint8)
np.savez(D / f"{room}_ggpt{n}.npz", names=names, w2c=w2c, sfm=c(s["points"])[m], sfm_rgb=col[m], net=c(net)[keep], net_rgb=col[keep], seconds=[t1 - t0, time.time() - t1])
print(room, n, f"matching and adjustment {t1 - t0:.0f} s, network {time.time() - t1:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
