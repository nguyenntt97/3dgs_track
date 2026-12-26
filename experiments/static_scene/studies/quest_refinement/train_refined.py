#!/usr/bin/env python3
"""RaDe-GS train.py with a chosen seed and, optionally, renders warped to the Quest rolling shutter before the loss.

  python train_refined.py SEED [--rs-grid grid.npz] <train.py args>
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDED = HERE.parents[3] / "experiments/static_scene/studies/preprocessing_benchmark/train_seeded.py"

if "--rs-grid" in sys.argv:
    i = sys.argv.index("--rs-grid")
    path = sys.argv[i + 1]
    del sys.argv[i:i + 2]
    sys.path[:0] = [str(HERE.parents[3] / "third_party/RaDe-GS"), str(HERE)]
    import gaussian_renderer
    from rolling_shutter import Warp
    warp, upstream = Warp(path), gaussian_renderer.render

    def render(cam, *args, **kw):
        out = upstream(cam, *args, **kw)
        out["render"] = warp(out["render"], cam.image_name)
        return out

    gaussian_renderer.render = render
    print("rolling-shutter warp on:", path)
sys.argv[0] = str(SEEDED)
runpy.run_path(str(SEEDED), run_name="__main__")
