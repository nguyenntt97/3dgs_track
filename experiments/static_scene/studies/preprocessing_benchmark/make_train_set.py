#!/usr/bin/env python3
"""Training-only view of a ba_sync.py dataset: held-out images (and dropped streams) are left out of images.txt."""

import argparse
import json
import math
import os
import random
import shutil
from pathlib import Path


def blur_filter(names, blur_px, limit, max_gap_s=0.5):
    """GoPro names with blur below the limit, plus the least blurred ones needed to leave no new gap above max_gap_s."""
    t = {n: int(n.split("_")[1].split(".")[0]) for n in names}
    order = sorted(names, key=t.get)
    keep = {n for n in order if blur_px[n] <= limit}
    while True:
        k = [i for i, n in enumerate(order) if n in keep]
        edges = [-1, *k, len(order)]
        add = []
        for i, j in zip(edges[:-1], edges[1:]):
            inside = order[i + 1:j]
            if inside and t[order[min(j, len(order) - 1)]] - t[order[max(i, 0)]] > 1000 * max_gap_s:
                add.append(min(inside, key=blur_px.get))
        if not add:
            return keep
        keep.update(add)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--drop-streams", nargs="*", default=[])
    ap.add_argument("--timing", type=Path, default=None, help="timing json with blur_deg, for --max-blur-px")
    ap.add_argument("--max-blur-px", type=float, default=None, help="drop GoPro training images with more motion blur than this")
    ap.add_argument("--random-seed", type=int, default=None, help="control: drop as many GoPro images as the limit would, but at random")
    a = ap.parse_args()
    held = json.loads(a.split.read_text())["images"]
    lines = [l for l in (a.src / "sparse/0/images.txt").read_text().splitlines()]
    dropped = set()
    if a.max_blur_px is not None:
        fr = json.loads(a.timing.read_text())["frames"]
        g = [e[9] for e in map(str.split, lines) if len(e) == 10 and e[9].startswith("gopro_") and e[9] not in held]
        g_cam = next(e[8] for e in map(str.split, lines) if len(e) == 10 and e[9].startswith("gopro_"))
        f = next(float(e[4]) for e in map(str.split, (a.src / "sparse/0/cameras.txt").read_text().splitlines()) if e and e[0] == g_cam)
        px = {n: math.radians(fr[n.split("_")[1].split(".")[0]]["blur_deg"]) * f for n in g}
        keep = blur_filter(g, px, a.max_blur_px)
        over = sum(px[n] > a.max_blur_px for n in keep)
        if a.random_seed is not None:
            keep = set(random.Random(a.random_seed).sample(sorted(g), len(keep)))
        dropped = set(g) - keep
        med = sorted(px[n] for n in keep)[len(keep) // 2]
        print(f"GoPro: kept {len(keep)} of {len(g)}, median blur {med:.1f} px" + (" (random control)" if a.random_seed is not None else f", {over} kept above the limit for coverage"))
    (a.dst / "sparse/0").mkdir(parents=True, exist_ok=True)
    for rel in ("images", "sparse/0/points3D.ply"):
        if (a.dst / rel).is_symlink():
            (a.dst / rel).unlink()
        os.symlink((a.src / rel).resolve(), a.dst / rel)
    shutil.copy(a.src / "sparse/0/cameras.txt", a.dst / "sparse/0/cameras.txt")
    n = 0
    with open(a.dst / "sparse/0/images.txt", "w") as f:
        for line in lines:
            e = line.split()
            if line.startswith("#"):
                f.write(line + "\n")
            elif len(e) == 10 and e[9] not in held and e[9] not in dropped and e[9].split("_")[0] not in a.drop_streams:
                f.write(line + "\n\n")
                n += 1
    print(f"{n} training images -> {a.dst}")


if __name__ == "__main__":
    main()
