#!/usr/bin/env python3
"""Refinement candidate "DMap": dense matching + dense bundle adjustment on overlapping windows of Quest training images (env dmap).

Each window holds consecutive stereo moments (held-out moments are left out). Lens parameters are held at the Quest calibration.
Per window it keeps poses (own scale and origin) and the sparse cloud; merge_dmap.py puts the windows into the trajectory's world.

  python run_dmap.py --out data/quest_refinement/dmap [--windows 0 1 2]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def windows(names, size, step):
    n = len(names)
    starts = list(range(0, max(1, n - size + step), step))
    return [names[max(0, min(s, n - size)):max(0, min(s, n - size)) + size] for s in starts if s < n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--images", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_radegs/images")
    ap.add_argument("--split", type=Path, default=ROOT / "experiments/static_scene/studies/preprocessing_benchmark/split_oic_5f_ais_seq1.json")
    ap.add_argument("--weights", type=Path, default=ROOT / "data/dmap_vs_ggpt/weights")
    ap.add_argument("--size", type=int, default=30, help="stereo moments per window")
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--windows", type=int, nargs="*", default=None)
    a = ap.parse_args()
    from dmap import reconstruct
    held = json.loads(a.split.read_text())["images"]
    key = lambda p: int(p.name.split("_")[1].split(".")[0])  # noqa: E731
    L = [p for p in sorted(a.images.glob("left_*.png"), key=key) if p.name not in held]
    R = {key(p): p for p in a.images.glob("right_*.png") if p.name not in held}
    import bisect
    rk = sorted(R)

    def near(t):
        i = bisect.bisect(rk, t)
        return R[min(rk[max(0, i - 1):i + 1], key=lambda x: abs(x - t))]

    W = windows([(p, near(key(p))) for p in L], a.size, a.step)
    print(f"{len(L)} stereo moments, {len(W)} windows", flush=True)
    for w in (a.windows if a.windows is not None else range(len(W))):
        dst = a.out / f"w{w:03d}"
        if (dst / "poses.npz").exists():
            continue
        src, tmp = a.out / "input" / f"w{w:03d}", a.out / "run" / f"w{w:03d}"
        shutil.rmtree(src, ignore_errors=True)   # links made by this script
        shutil.rmtree(tmp, ignore_errors=True)   # unfinished output of this script
        for l, r in W[w]:
            for s, p in (("left", l), ("right", r)):
                (src / s).mkdir(parents=True, exist_ok=True)
                if not (src / s / p.name).exists():
                    os.symlink(p.resolve(), src / s / p.name)
        cal = a.out / "cameras.txt"
        cal.write_text("left/ left PINHOLE\nright/ right PINHOLE\n")
        model = a.out / "input" / f"w{w:03d}_calib"
        shutil.rmtree(model, ignore_errors=True)
        write_calibration(model, src)
        t0 = time.time()
        r = reconstruct(str(src), out=str(tmp), weights=str(a.weights), config={"model": "vggt-omega"}, intrinsics=str(model),
                        overrides={"compute.attention": "sampled"})
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("poses.npz", "metrics.json", "timings.json", "config.yaml"):
            shutil.copy(tmp / f, dst / f)
        shutil.copytree(tmp / "sparse/0", dst / "sparse", dirs_exist_ok=True)
        if (tmp / "points.ply").exists():
            shutil.move(tmp / "points.ply", dst / "points.ply")
        shutil.rmtree(tmp)
        print(f"window {w}: {r.summary['registered']} of {r.summary['total']} registered, {time.time() - t0:.0f} s", flush=True)


def write_calibration(model, src):
    """COLMAP model with the Quest calibration (pixel centres at 0.5) and one placeholder pose per image."""
    import numpy as np
    import pycolmap
    rec = pycolmap.Reconstruction()
    n = 0
    for cid, (s, f) in enumerate((("left", 586.5), ("right", 586.0)), 1):
        cam = pycolmap.Camera(model="PINHOLE", width=864, height=864, params=[f, f, 432.0, 432.0], camera_id=cid)
        rec.add_camera_with_trivial_rig(cam)
        for p in sorted((src / s).iterdir()):
            n += 1
            im = pycolmap.Image(name=f"{s}/{p.name}", camera_id=cid, image_id=n)
            rec.add_image_with_trivial_frame(im, pycolmap.Rigid3d(pycolmap.Rotation3d(np.array([0, 0, 0, 1.0])), np.zeros(3)))
    model.mkdir(parents=True)
    rec.write(str(model))


if __name__ == "__main__":
    sys.exit(main())
