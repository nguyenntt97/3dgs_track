#!/usr/bin/env python3
"""RaDe-GS train.py with seed + per-image loss weights from a JSON map (leaves third_party/RaDe-GS untouched).
Usage: python train_weighted.py SEED WEIGHTS_JSON <train.py args>
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

RADE = Path(__file__).resolve().parents[4] / "third_party/RaDe-GS"
sys.path.insert(0, str(RADE))
import utils.general_utils as gu  # noqa: E402

seed = int(sys.argv.pop(1))
weights_path = Path(sys.argv.pop(1))
IMG_WEIGHTS = json.loads(weights_path.read_text())

upstream = gu.safe_state


def safe_state(silent):
    upstream(silent)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


gu.safe_state = safe_state

src = (RADE / "train.py").read_text()
target = "        loss.backward()"
replacement = "        loss = loss * float(IMG_WEIGHTS.get(viewpoint_cam.image_name, 1.0))\n        loss.backward()"
assert target in src, "Expected loss.backward() line not found in RaDe-GS train.py"
src = src.replace(target, replacement, 1)

sys.argv[0] = str(RADE / "train.py")
ns = {"__name__": "__main__", "__file__": sys.argv[0], "IMG_WEIGHTS": IMG_WEIGHTS}
exec(compile(src, str(RADE / "train.py"), "exec"), ns)
