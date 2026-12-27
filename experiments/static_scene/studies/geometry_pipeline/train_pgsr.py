#!/usr/bin/env python3
"""E2: PGSR on the same training folder, then its own renders and depth of the held-out views.  python train_pgsr.py SEED <train.py args>

Takes the arguments that train.sh gives to RaDe-GS. PGSR's published settings, with its exposure compensation on, as in our RaDe-GS runs.
Code: data/geometry_pipeline/code/PGSR (research use only). Its rasterizer and a one-function stand-in for pytorch3d are in code/pgsr_site.
PGSR defines depth by its own planes, so score_model.py reads <model>/own/ instead of rendering the model with RaDe-GS.
"""

import json
import os
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
C = ROOT / "data/geometry_pipeline/code"
sys.dont_write_bytecode = True
sys.path[:0] = [str(C / "PGSR"), str(C / "pgsr_site")]
os.chdir(C / "PGSR")
import numpy as np  # noqa: E402
import scene.dataset_readers as readers  # noqa: E402
import torch  # noqa: E402
import utils.general_utils as gu  # noqa: E402
from plyfile import PlyData, PlyElement  # noqa: E402

seed, upstream = int(sys.argv.pop(1)), gu.safe_state


def safe_state(silent):
    upstream(silent)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


gu.safe_state = safe_state
i = sys.argv.index("--use_decoupled_appearance")
sys.argv[i : i + 2] = ["--exposure_compensation"]
sys.argv[0] = "train.py"
out, room = Path(sys.argv[sys.argv.index("-m") + 1]), Path(sys.argv[sys.argv.index("-s") + 1]).parent.name
scene = Path(sys.argv[sys.argv.index("-s") + 1]).resolve()
(out / "input/sparse").mkdir(parents=True, exist_ok=True)       # PGSR looks for sparse/, not sparse/0/, and writes into it, so it gets copies
if not (out / "input/images").exists():
    (out / "input/images").symlink_to((scene / "images").resolve())
for n in ("cameras.txt", "images.txt"):
    shutil.copy(scene / "sparse/0" / n, out / "input/sparse" / n)
start = PlyData.read(str(scene / "sparse/0/points3D.ply"))["vertex"]
readers.read_points3D_text = lambda _: (np.stack([start[c] for c in "xyz"], 1), np.stack([start[c] for c in ("red", "green", "blue")], 1), None)
sys.argv[sys.argv.index("-s") + 1] = str(out / "input")
exec(compile(Path("train.py").read_text(), "train.py", "exec"), {"__name__": "__main__"})
torch.cuda.empty_cache()

from gaussian_renderer import render  # noqa: E402
from PIL import Image  # noqa: E402
from scene.cameras import Camera  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402

f = out / "point_cloud/iteration_30000/point_cloud.ply"
g = GaussianModel(3)
g.load_ply(str(f))


class Pipe:
    convert_SHs_python = compute_cov3D_python = debug = False


(out / "own").mkdir(exist_ok=True)
V = json.loads((ROOT / f"data/robot_height_views/scenes/{room}/views.json").read_text())
for k, v in V.items():
    if not v["role"].startswith("test"):
        continue
    w = np.linalg.inv(np.array(v["c2w"]))
    cam = Camera(0, w[:3, :3].T, w[:3, 3], 2 * np.arctan(v["w"] / 2 / v["fx"]), 2 * np.arctan(v["h"] / 2 / v["fy"]), v["w"], v["h"], "", k, 0, preload_img=False)
    with torch.no_grad():
        r = render(cam, g, Pipe, torch.zeros(3, device="cuda"), return_depth_normal=False)
    Image.fromarray((r["render"].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()).save(out / "own" / f"{k}.png", compress_level=1)
    np.save(out / "own" / f"{k}.npy", r["plane_depth"].squeeze().float().cpu().numpy())
# the loader of RaDe-GS expects its 3D filter; zero means no filter
p = PlyData.read(str(f))["vertex"].data
q = np.empty(len(p), dtype=p.dtype.descr + [("filter_3D", "f4")])
for n in p.dtype.names:
    q[n] = p[n]
q["filter_3D"] = 0
PlyData([PlyElement.describe(q, "vertex")]).write(str(f))
