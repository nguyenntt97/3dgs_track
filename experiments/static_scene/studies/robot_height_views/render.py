#!/usr/bin/env python3
"""Render a trained model at the held-out spots, low and high.  python render.py ROOM MODEL_DIR ITERATION"""

import sys
from pathlib import Path

from PIL import Image

from common import load, shoot, views

room, model, it = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
g = load(model / f"point_cloud/iteration_{it}/point_cloud.ply")
(model / "test").mkdir(exist_ok=True)
for n, v in views(room, "test_low", "test_high").items():
    Image.fromarray(shoot(g, v)).save(model / "test" / f"{n}.png", compress_level=1)
print(model.name, int(g.get_xyz.shape[0]), "Gaussians, rendered")
