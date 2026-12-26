#!/usr/bin/env python3
"""Quest depth maps with their own recorded pose, for scoring rendered depth.

The recorded depth time is about 53 ms later than the headset pose it was taken from (fit of the recorded depth pose
against the headset trajectory). The pose is therefore used as recorded and never looked up by time; --time-shift-ms
only selects which slow tracking correction applies.

Run in the dn-splatter env (needs OpenQuestCapture's quest-3d-reconstruction package).
Output npz: depth (N,h,w) metres z-depth, t_ms, side, K (OpenCV pixels), c2w (N,4,4) in the
prepared (uncorrected) world.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "projects/OpenQuestCapture/OpenQuestCapture/quest-3d-reconstruction/scripts"))
from dataio.data_io import DataIO  # noqa: E402
from models.side import Side  # noqa: E402
from models.transforms import CoordinateSystem  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--traj", type=Path, required=True)
    ap.add_argument("--every", type=int, default=12)
    ap.add_argument("--time-shift-ms", type=float, default=-53.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    W = np.asarray(json.loads((a.prepared / "transforms.json").read_text())["world_from_colmap"])
    tr = np.load(a.traj)
    io = DataIO(project_dir=a.prepared / "work")
    out = dict(depth=[], t_ms=[], side=[], K=[], c2w=[])
    for side in Side:
        ds = io.depth.load_depth_dataset(side=side, use_cache=True)
        c2w = W @ ds.transforms.convert_coordinate_system(target_coordinate_system=CoordinateSystem.COLMAP, is_camera=True).extrinsics_cw
        K = ds.get_intrinsic_matrices().astype(np.float64)
        K[:, 0, 2] = ds.widths - K[:, 0, 2]  # the depth cx is mirrored (see prepare_dataset.py)
        K[:, :2, 2] -= 0.5  # pixel centres at integers
        for i in range(a.every // 2, len(ds.timestamps), a.every):
            t = float(ds.timestamps[i]) + a.time_shift_ms
            d = io.depth.load_depth_map_by_index(side=side, dataset=ds, index=i)
            if d is None or not tr["t_ms"][0] < t < tr["t_ms"][-1]:
                continue
            for k, v in zip(out, (d, t, side.name.lower(), K[i], c2w[i])):
                out[k].append(v)
    out = {k: np.asarray(v) for k, v in out.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    for s in np.unique(out["side"]):
        print(s, (out["side"] == s).sum(), "maps, median depth", np.median(out["depth"][out["side"] == s]).round(2), "m")


if __name__ == "__main__":
    main()
