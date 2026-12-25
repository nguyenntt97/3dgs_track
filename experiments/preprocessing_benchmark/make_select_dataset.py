#!/usr/bin/env python3
"""V3 dataset: the source dataset with the GoPro frames chosen by select_frames.py. Unchanged images are linked.

Rough poses are made exactly as in quest_to_radegs.py (same offset, extrinsic and lens), so only the frames differ.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ba_common import read_dataset, slot_ts, stream_of, write_images_txt  # noqa: E402
from quest_to_radegs import LeftTrajectory, gopro_undistort_maps  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_radegs")
    ap.add_argument("--timing", type=Path, required=True)
    ap.add_argument("--gopro-calib", type=Path, default=ROOT / "third_party/ispace/config/gopro/gopro_quest3_2704x1520.json")
    ap.add_argument("--dst", type=Path, required=True)
    a = ap.parse_args()
    T = json.loads(a.timing.read_text())
    conv = json.loads((a.src / "conversion.json").read_text())
    cams, images = read_dataset(a.src)
    left = sorted((slot_ts(im["name"]), im["c2w"]) for im in images if stream_of(im["name"]) == "left")
    traj = LeftTrajectory([t for t, _ in left], [c for _, c in left])
    T_LG = np.asarray(json.loads(Path(conv["extrinsic"]).read_text())["T_quest_left_from_gopro"])
    cal = json.loads(a.gopro_calib.read_text())
    K, dist = np.reshape(cal["intrinsic"]["doubles"], (3, 3)), np.asarray(cal["distortion"]["doubles"])
    src_wh = cal["resolution"]["width"], cal["resolution"]["height"]
    c = next(cams[im["cam"]] for im in images if stream_of(im["name"]) == "gopro")
    Kn, mx, my = gopro_undistort_maps(K, dist, src_wh, (c["w"], c["h"]))
    assert abs(Kn[0, 0] - c["K"][0, 0]) < 1e-3

    img = a.dst / "images"
    img.mkdir(parents=True, exist_ok=True)
    (a.dst / "sparse/0").mkdir(parents=True, exist_ok=True)
    rows, want = [], {}
    check = []  # unchanged first-copy frames, decoded again to prove both decoding paths give the same picture
    for im in images:
        c2w = im["c2w"]
        if stream_of(im["name"]) == "gopro":
            f = T["frames"][str(slot_ts(im["name"]))]
            t = float(np.clip(f["corrected_ms"] + conv["gopro_time_offset_ms"], traj.ts[0], traj.ts[-1]))
            c2w = traj(t) @ T_LG
            if f["changed"]:
                want[f["index"]] = im["name"]
            elif f["index"] == f["first_copy"] and len(check) < 5 and f["index"] % 7 == 0:
                want[f["index"]] = None
                check.append((f["index"], im["name"]))
        rows.append((im["name"], im["cam"], c2w))
    names = {n for n in want.values() if n}
    for name, _, _ in rows:
        p = img / name
        if p.is_symlink() or p.exists():
            p.unlink()
        if name not in names:
            os.symlink((a.src / "images" / name).resolve(), p)
    write_images_txt(a.dst / "sparse/0/images.txt", rows)
    for rel in ("sparse/0/cameras.txt", "sparse/0/points3D.ply"):
        p = a.dst / rel
        if p.is_symlink():
            p.unlink()
        os.symlink((a.src / rel).resolve(), p)
    (a.dst / "conversion.json").write_text(json.dumps(dict(conv, frame_times=str(a.timing)), indent=2))

    by_index = dict(check)

    def work(i, bgr):
        und = cv2.remap(bgr, mx, my, cv2.INTER_LANCZOS4)
        if want[i]:
            cv2.imwrite(str(img / want[i]), und)
            return None
        old = cv2.imread(str(a.src / "images" / by_index[i]))
        return float(np.abs(und.astype(np.int16) - old).mean())

    cap = cv2.VideoCapture(T["video"])
    last, diffs, futs = max(want), [], []
    with ThreadPoolExecutor(8) as ex:
        for i in range(last + 1):
            if not cap.grab():
                sys.exit(f"video ended at frame {i}")
            if i in want:
                futs.append(ex.submit(work, i, cap.retrieve()[1]))
                while len(futs) > 24:  # keep memory bounded
                    diffs.append(futs.pop(0).result())
        diffs += [f.result() for f in futs]
    d = [x for x in diffs if x is not None]
    print(f"{len(names)} GoPro images replaced, {len(rows)} images in total; decoding check: mean difference {np.round(d, 2).tolist()} grey levels")
    if not d or max(d) > 3:
        sys.exit("decoded frames do not match the dataset: wrong frame index or colour conversion")


if __name__ == "__main__":
    main()
