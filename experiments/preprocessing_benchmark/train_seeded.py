#!/usr/bin/env python3
"""RaDe-GS train.py with a chosen random seed (upstream always uses 0).  python train_seeded.py SEED <train.py args>"""

import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

RADE = Path(__file__).resolve().parents[2] / "third_party/RaDe-GS"
sys.path.insert(0, str(RADE))
import utils.general_utils as gu  # noqa: E402

seed = int(sys.argv.pop(1))
upstream = gu.safe_state


def safe_state(silent):
    upstream(silent)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


gu.safe_state = safe_state
sys.argv[0] = str(RADE / "train.py")
runpy.run_path(sys.argv[0], run_name="__main__")
