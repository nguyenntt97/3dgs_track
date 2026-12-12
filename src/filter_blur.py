"""Drop motion-blurred frames from a RaDe-GS (COLMAP text) dataset.

Sharpness = variance of the Laplacian of the grayscale image (half resolution).
Because absolute sharpness depends on scene content, each frame is scored
relative to the rolling median of its own camera stream (same image-name
prefix, ordered by timestamp). Frames scoring below --threshold are dropped. That relative score misses
sustained blur (a whole turn is blurred), so frames whose camera rotates faster
than --max-ang-speed deg/s (from the dataset's own poses) are dropped as well:
for the GoPro, blur and pose error from residual time-sync error both scale with
angular speed.

The output dataset reuses the source images/ and points3D.ply via symlinks and
only writes a filtered sparse/0/images.txt, so it costs no disk space.

    python src/filter_blur.py --src data/processed/X_radegs --dst data/processed/X_radegs_sharp \
        --streams gopro --threshold 0.6 --max-ang-speed 40
"""

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def sharpness(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def rolling_median(x, win):
    h = win // 2
    return np.array([np.median(x[max(0, i - h): i + h + 1]) for i in range(len(x))])


def angular_speed(ts_s, lines):
    """Per-frame rotation speed (rad/s): mean of the two adjacent finite differences."""
    q = np.array([[float(v) for v in l.split()[1:5]] for l in lines])  # qw qx qy qz
    rot = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    d = (rot[1:] * rot[:-1].inv()).magnitude() / np.maximum(np.diff(ts_s), 1e-3)
    w = np.zeros(len(lines))
    w[1:] += d
    w[:-1] += d
    w[1:-1] /= 2
    return w


def read_images_txt(path):
    """Return header lines and a list of (name, line1, line2) entries."""
    lines = Path(path).read_text().splitlines()
    header = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    entries = []
    i = 0
    while i < len(body):
        if not body[i].strip():
            i += 1
            continue
        l1 = body[i]
        l2 = body[i + 1] if i + 1 < len(body) else ""
        entries.append((l1.split()[9], l1, l2))
        i += 2
    return header, entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--streams", nargs="+", default=["gopro"],
                    help="image-name prefixes to filter (left, right, gopro)")
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="drop frames with sharpness < threshold * rolling median")
    ap.add_argument("--max-ang-speed", type=float, default=None,
                    help="also drop frames rotating faster than this (deg/s)")
    ap.add_argument("--window", type=int, default=31, help="rolling-median window (frames)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    src, dst = Path(args.src).resolve(), Path(args.dst)
    header, entries = read_images_txt(src / "sparse/0/images.txt")

    keep = {name: True for name, _, _ in entries}
    report = {}
    for stream in args.streams:
        items = sorted(((int(n.split("_")[1].split(".")[0]), n, l1) for n, l1, _ in entries
                        if n.startswith(stream + "_")))
        if not items:
            continue
        names = [n for _, n, _ in items]
        with ThreadPoolExecutor(args.workers) as ex:
            s = np.array(list(ex.map(sharpness, (src / "images" / n for n in names))))
        rel = s / np.maximum(rolling_median(s, args.window), 1e-6)
        drop_blur = rel < args.threshold
        drop = drop_blur.copy()
        if args.max_ang_speed is not None:
            w = np.degrees(angular_speed(np.array([t for t, _, _ in items]) / 1000.0,
                                         [l for _, _, l in items]))
            drop |= w > args.max_ang_speed
        for n, d in zip(names, drop):
            keep[n] = not d
        report[stream] = dict(n=len(names), dropped=int(drop.sum()),
                              dropped_rel_sharpness=int(drop_blur.sum()),
                              rel_p10=float(np.percentile(rel, 10)),
                              rel_p50=float(np.percentile(rel, 50)))
        print(f"{stream}: {len(names)} frames, dropped {drop.sum()} "
              f"({100 * drop.mean():.1f}%), rel sharpness p10 {report[stream]['rel_p10']:.2f}")

    (dst / "sparse/0").mkdir(parents=True, exist_ok=True)
    for link, target in [(dst / "images", src / "images"),
                         (dst / "sparse/0/points3D.ply", src / "sparse/0/points3D.ply")]:
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(target, link)
    shutil.copy(src / "sparse/0/cameras.txt", dst / "sparse/0/cameras.txt")
    kept = [(n, l1, l2) for n, l1, l2 in entries if keep[n]]
    with open(dst / "sparse/0/images.txt", "w") as f:
        f.write("\n".join(header) + "\n")
        for _, l1, l2 in kept:
            f.write(l1 + "\n" + l2 + "\n")
    conv = json.loads((src / "conversion.json").read_text()) if (src / "conversion.json").exists() else {}
    conv["blur_filter"] = dict(src=str(src), streams=args.streams, threshold=args.threshold,
                               window=args.window, report=report, n_images=len(kept))
    (dst / "conversion.json").write_text(json.dumps(conv, indent=2))
    print(f"kept {len(kept)}/{len(entries)} images -> {dst}")


if __name__ == "__main__":
    main()
