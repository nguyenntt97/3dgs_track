#!/usr/bin/env python3
"""DifixPost: repair the rendered test views, model unchanged.  python repair_post.py ROOM MODEL_DIR OUT_DIR   (difix env)

The reference photo comes from the training photos only. Held-out photos are never opened here.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import photo, views
from difix import Difix, nearest_ref

room, model, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
(out / "test").mkdir(parents=True, exist_ok=True)
fix, cands = Difix(), [(n, v["c2w"]) for n, v in views(room, "train").items()]
ts = []
for n, v in views(room, "test_low", "test_high").items():
    r = cands[nearest_ref(v["c2w"], cands)][0]
    im, ref = np.asarray(Image.open(model / "test" / f"{n}.png")), photo(room, r)
    t = time.time()
    x = fix(im, ref)
    ts.append(time.time() - t)
    Image.fromarray(x).save(out / "test" / f"{n}.png", compress_level=1)
print(f"{len(ts)} images, median {np.median(ts):.2f} s each, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
