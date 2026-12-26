#!/usr/bin/env python3
"""Fixed test split, made once before any variant is run.

  interleaved: of every 8 consecutive moments, the one with the least GoPro motion blur (gyro x exposure)
  block:       a few 2 s blocks, evenly spaced (harder: no neighbours 0.1 s away)

A moment is held out in all three cameras (Quest-left, the nearest Quest-right, GoPro), otherwise the other eye
gives the answer away. Labels are stored per image name.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from ba_common import read_dataset, slot_ts, stream_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--timing", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--block-s", type=float, default=2.0)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists: the split is made once. Delete it by hand to change it.")

    names = [im["name"] for im in read_dataset(a.dataset)[1]]
    ts = {s: np.array(sorted(slot_ts(n) for n in names if stream_of(n) == s)) for s in ("left", "right", "gopro")}
    timing = json.loads(a.timing.read_text())["frames"]
    left = ts["left"]
    lo, hi = left[0], left[-1]
    label = {}
    for k in range(a.blocks):
        c = lo + (k + 0.5) / a.blocks * (hi - lo)
        for t in left[np.abs(left - c) <= 500 * a.block_s]:
            label[int(t)] = "block"
    gopro = set(ts["gopro"].tolist())
    for g in range(0, len(left), a.every):
        grp = [int(t) for t in left[g:g + a.every]]
        if any(t in label for t in grp) or len(grp) < a.every:
            continue
        cand = [t for t in grp if t in gopro]
        if cand:
            label[min(cand, key=lambda t: timing[str(t)]["blur_deg"])] = "interleaved"
    images = {}
    for t, l in label.items():
        images[f"left_{t}.png"] = l
        r = int(ts["right"][np.abs(ts["right"] - t).argmin()])
        if abs(r - t) <= 40:
            images[f"right_{r}.png"] = l
        if t in gopro:
            images[f"gopro_{t}.png"] = l
    count = {f"{s}/{l}": sum(1 for n, x in images.items() if stream_of(n) == s and x == l)
             for s in ts for l in ("interleaved", "block")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(dataset=str(a.dataset), every=a.every, blocks=a.blocks, block_s=a.block_s,
                                     counts=count, n_total=len(names), images=images), indent=1))
    print(count, f"held out {len(images)} of {len(names)}")


if __name__ == "__main__":
    main()
