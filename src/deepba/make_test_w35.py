"""Records of the 35 % window test set: the same draws as in probe_protocol.py (seed 0)."""
import json
from pathlib import Path

import numpy as np

from probe_protocol import draw

root = Path(__file__).resolve().parents[2] / "data/co3dv2"; rng = np.random.default_rng(0)
out = [dict(r, split="test_w35", frames=[r["frames"][k] for k in draw(len(r["frames"]), .35, rng)]) for r in json.load(open(root / "dense_test.json"))]
json.dump(out, open(root / "test_w35.json", "w")); print(len(out), "scenes")
