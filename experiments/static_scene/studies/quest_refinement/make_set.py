#!/usr/bin/env python3
"""Training set of one variant: Quest training images with the variant's poses and starting points (held-out images left out)."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from ba_common import read_dataset, stream_of, write_images_txt  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--ba", type=Path, required=True)
ap.add_argument("--poses", type=Path, default=None)
ap.add_argument("--points", type=Path, default=None)
ap.add_argument("--split", type=Path, default=ROOT / "experiments/static_scene/studies/preprocessing_benchmark/split_oic_5f_ais_seq1.json")
ap.add_argument("--dst", type=Path, required=True)
a = ap.parse_args()
held = json.loads(a.split.read_text())["images"]
_, images = read_dataset(a.ba / "dataset")
new = {}
if a.poses:
    z = np.load(a.poses)
    new = dict(zip(z["names"].astype(str), z["c2w"]))
use = [(im["name"], im["cam"], new[im["name"]] if a.poses else im["c2w"]) for im in images
       if stream_of(im["name"]) != "gopro" and im["name"] not in held]
s = a.dst / "sparse/0"
s.mkdir(parents=True, exist_ok=True)
for link, target in ((a.dst / "images", a.ba / "dataset/images"), (s / "points3D.ply", a.points or a.ba / "dataset/sparse/0/points3D.ply")):
    if link.is_symlink():
        link.unlink()
    os.symlink(target.resolve(), link)
shutil.copy(a.ba / "dataset/sparse/0/cameras.txt", s / "cameras.txt")
write_images_txt(s / "images.txt", use)
print(f"{len(use)} training images -> {a.dst}")
