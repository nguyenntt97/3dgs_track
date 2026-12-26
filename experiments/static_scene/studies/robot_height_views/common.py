"""Cameras, paths and rendering shared by the scripts of this study."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DATA = ROOT / "data/robot_height_views"
OUT = ROOT / "outputs/robot_height_views"
sys.path.insert(0, str(ROOT / "third_party/RaDe-GS"))

_s = importlib.util.spec_from_file_location("score_nvs", HERE.parent / "preprocessing_benchmark/score_nvs.py")
nvs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(nvs)  # the scoring functions of preprocessing_benchmark: Cam, Pipe, color_fit, ssim


def views(room, *roles):
    v = json.loads((DATA / "scenes" / room / "views.json").read_text())
    return {k: x for k, x in sorted(v.items()) if not roles or x["role"] in roles}


def photo(room, name):
    return np.asarray(Image.open(DATA / "scenes" / room / "images" / f"{name}.png").convert("RGB"))


@torch.no_grad()
def shoot(g, v, c2w=None):
    """Render as uint8 RGB. Horizontal and vertical focal lengths are equal in this dataset to better than 0.1%."""
    im = nvs.render(nvs.Cam(v["w"], v["h"], v["fx"], np.array(v["c2w"] if c2w is None else c2w)), g, nvs.Pipe, nvs.BG, 0.0, require_depth=False)["render"]
    return (im.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()


def load(ply):
    g = nvs.GaussianModel(3)
    g.load_ply(str(ply))
    return g
