#!/usr/bin/env python3
"""Create filtered training datasets for preprocessing ablations (symlinks images/ and points3D.ply)."""

import argparse
import json
import math
import os
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--timing", type=Path, default=None, help="prep/timing.json for dedup/blur filtering")
    ap.add_argument("--dedup-gopro", action="store_true", help="keep only first_copy GoPro frames")
    ap.add_argument("--max-blur-px", type=float, default=None, help="drop GoPro frames with gyro blur > max_blur_px")
    ap.add_argument("--f-gopro", type=float, default=562.374831, help="GoPro focal length in px at training size")
    a = ap.parse_args()

    held = set(json.loads(a.split.read_text())["images"])
    timing = json.loads(a.timing.read_text())["frames"] if a.timing else {}

    (a.dst / "sparse/0").mkdir(parents=True, exist_ok=True)
    for rel in ("images", "sparse/0/points3D.ply"):
        dst_rel = a.dst / rel
        if dst_rel.is_symlink() or dst_rel.exists():
            dst_rel.unlink()
        os.symlink((a.src / rel).resolve(), dst_rel)
    shutil.copy(a.src / "sparse/0/cameras.txt", a.dst / "sparse/0/cameras.txt")

    n_quest, n_gopro, n_drop_dup, n_drop_blur = 0, 0, 0, 0
    with open(a.dst / "sparse/0/images.txt", "w") as f:
        for line in (a.src / "sparse/0/images.txt").read_text().splitlines():
            e = line.split()
            if line.startswith("#"):
                f.write(line + "\n")
                continue
            if len(e) != 10:
                continue
            name = e[9]
            if name in held:
                continue
            if name.startswith("gopro_"):
                slot = name.split("_")[1].split(".")[0]
                info = timing.get(slot)
                if a.dedup_gopro and info is not None and info["index"] != info["first_copy"]:
                    n_drop_dup += 1
                    continue
                if a.max_blur_px is not None and info is not None:
                    blur_px = math.radians(info["blur_deg"]) * a.f_gopro
                    if blur_px > a.max_blur_px:
                        n_drop_blur += 1
                        continue
                n_gopro += 1
            else:
                n_quest += 1
            f.write(line + "\n\n")

    print(
        f"{n_quest + n_gopro} training images (quest={n_quest}, gopro={n_gopro}, "
        f"dropped_dup={n_drop_dup}, dropped_blur={n_drop_blur}) -> {a.dst}"
    )


if __name__ == "__main__":
    main()
