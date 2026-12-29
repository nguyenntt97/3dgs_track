"""True distance of the labelled person in TPT-Bench 0015, from the lidar. No image content is used.

Usage: python tpt_truth.py        (after extract_tpt_bench.py)
Writes data/owner_model_tracking/tpt_bench_0015/truth/scans.npz (one row per lidar scan) and points/<scan stamp>.npy
(the lidar points on the person: x, y, z in the color camera frame, x right, y down, z forward, in m).

How: the label is a box on the panorama. All lidar points inside its middle are split by range into groups. At the range of each group, the
top edge of the box has some height above the floor. The person is the largest group for which that height fits a head (HEAD). With none,
the scan is kept with trust = 0 and must not be used as truth. Scans that jump away from their neighbors also lose their trust.
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data/owner_model_tracking/tpt_bench_0015"
LABELS = ROOT / "data/tpt_bench/GTs/0015.json"
FRAMES, OUT = DATA / "frames", DATA / "truth"

# Published calibration (TPT-BENCH-TOOLS, after_241216), then our correction: point-to-plane fit of the lidar to the ZED depth
# on 48 scans where the cart stood still. The two halves of those scans agree to 0.3 cm and 0.2 degrees, two places to 2.4 cm.
R_LIDAR = Rot.from_rotvec(np.radians([-0.43, -0.55, -0.66])).as_matrix() @ Rot.from_quat([.468, -.458, .537, .532]).as_matrix()
T_LIDAR = np.array([.109, -.105, -.090]) + np.array([-.018, .053, .056])
R_PANO = Rot.from_quat([.065, .015, -.009, .998]).as_matrix()  # color camera -> panorama
T_PANO = np.array([-.107, .306, .109])
# Clock corrections to the color camera's clock, from the cart's turning rate seen by each sensor.
PANO_LATE, LIDAR_LATE = 0.114, -0.011
W, H = 1920, 960
HEAD = 1.35, 1.80  # m, measured at the front of the body, so a little lower than the real height
MAX_JUMP = .45  # m from the median of the trusted scans within 0.5 s


def labels():
    """(time on the color clock, box u v w h, state) with state 1 = visible, 2 = behind glass, 0 = absent."""
    g = json.load(open(LABELS))
    k = sorted(g, key=int)
    t = np.array([int(x) for x in k]) / 1e9 + PANO_LATE
    box = np.array([g[x]["bbox"] if g[x]["is_exist"] else [np.nan] * 4 for x in k], float)
    state = np.array([0 if not g[x]["is_exist"] else 2 if g[x]["is_behind_glass"] == 1 else 1 for x in k])
    return t, box, state


def pano_angles(X):
    """Direction of color-camera points on the panorama: azimuth and elevation (down positive), in panorama pixels."""
    P = X @ R_PANO.T + T_PANO
    return (np.arctan2(P[:, 0], P[:, 2]) / (2 * np.pi) + .5) * W, (np.arcsin(P[:, 1] / np.linalg.norm(P, axis=1)) / np.pi + .5) * H


def box_height(b, side, dist, plane):
    """Height above the floor of the top (side 0) or bottom (side 1) of a panorama box, at a horizontal range from the color camera."""
    az, el = ((b[0] + b[2] / 2) / W - .5) * 2 * np.pi, ((b[1] + side * b[3]) / H - .5) * np.pi
    ray = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)]) @ R_PANO
    c = -T_PANO @ R_PANO
    s = dist / np.hypot(ray[0], ray[2])
    s -= (np.hypot(*(c + s * ray)[[0, 2]]) - dist) / np.hypot(ray[0], ray[2])
    return (c + s * ray) @ plane[:3] + plane[3]


def floor(X, up):
    """Plane n.x + h = 0 with n up and h the height of the color camera, from points around the cart."""
    rng, best, keep = np.random.default_rng(0), 0, None
    for _ in range(150):
        a, b, c = X[rng.integers(len(X), size=3)]
        n = np.cross(b - a, c - a)
        n = n / (np.linalg.norm(n) + 1e-9)
        n *= np.sign(n @ up)
        if n @ up < .97:
            continue
        k = np.abs((X - a) @ n) < .02
        if k.sum() > best:
            best, keep = k.sum(), k
    if keep is None or best < 300:
        return np.full(4, np.nan)
    c = X[keep].mean(0)
    n = np.linalg.svd(X[keep] - c, full_matrices=False)[2][2]
    n *= np.sign(n @ up)
    return np.r_[n, -c @ n]


def scan(job):
    stamp, (tl, box, state) = job
    P = np.load(FRAMES / f"lidar/{stamp}.npy").astype(np.float64)  # 32 bit cannot hold the time
    X = P[:, :3] @ R_LIDAR.T + T_LIDAR
    time = stamp / 1e9 + LIDAR_LATE + P[:, 3]
    row = dict(stamp=stamp, t=stamp / 1e9 + LIDAR_LATE + .05, state=-1, n=0, share=np.nan, dist=np.nan, depth=np.nan, spread=np.nan, trust=0, top=np.nan, bottom=np.nan,
               x=np.nan, plane=np.full(4, np.nan), box=np.full(4, np.nan))
    near = (np.linalg.norm(X, axis=1) < 4) & (X[:, 1] > .15) & (X[:, 2] > .2)
    if near.sum() > 1000:
        row["plane"] = floor(X[near], np.array([0, -np.cos(.17), -np.sin(.17)]) * np.array([1, 1, -1]))
    i = np.abs(tl - row["t"]).argmin()
    if abs(tl[i] - row["t"]) > .08:
        return row, None
    row["state"] = state[i]
    if state[i] == 0:
        return row, None
    # box at the time the lidar beam passed the person
    u, v = pano_angles(X)
    around = np.abs(u - box[i, 0] - box[i, 2] / 2) < box[i, 2]
    if around.any():
        row["t"] = float(np.median(time[around]))
    j = np.searchsorted(tl, row["t"])
    b = box[i]
    if 0 < j < len(tl) and state[j] and state[j - 1]:
        a = (row["t"] - tl[j - 1]) / (tl[j] - tl[j - 1])
        b = box[j - 1] * (1 - a) + box[j] * a
    row["box"] = b
    r = np.hypot(X[:, 0], X[:, 2])
    n = row["plane"]
    above = (X @ n[:3] + n[3] if np.isfinite(n[0]) else -X[:, 1] + .45) > .10
    inside = (np.abs(u - b[0] - b[2] / 2) < .35 * b[2]) & (v > b[1]) & (v < b[1] + b[3]) & (r > .25) & above
    if inside.sum() < 15:
        return row, None
    s = np.sort(r[inside])
    cut = np.flatnonzero(np.diff(s) > np.maximum(.25, .04 * s[:-1]))
    lo, hi = np.r_[0, cut + 1], np.r_[cut, len(s) - 1]
    size = hi - lo + 1
    top = np.array([box_height(b, 0, np.median(s[l:h + 1]), n) for l, h in zip(lo, hi)])
    fits = (top > HEAD[0]) & (top < HEAD[1]) & (size >= 15)
    c = np.where(fits, size, size * 1e-6).argmax()
    row.update(trust=int(fits[c]), top=top[c])
    row["bottom"] = box_height(b, 1, np.median(s[lo[c]:hi[c] + 1]), n)
    row["share"] = (hi[c] - lo[c] + 1) / len(s)
    # the same group in the full width of the box, so that arms and both legs are kept
    k = (np.abs(u - b[0] - b[2] / 2) < .55 * b[2]) & (v > b[1]) & (v < b[1] + b[3]) & above & (r >= s[lo[c]] - .1) & (r <= s[hi[c]] + .1)
    Y = X[k]
    row.update(n=int(k.sum()), dist=np.median(r[k]), depth=np.median(Y[:, 2]), x=np.median(Y[:, 0]), spread=np.percentile(r[k], 90) - np.percentile(r[k], 10))
    return row, Y.astype(np.float32)


def main():
    (OUT / "points").mkdir(parents=True, exist_ok=True)
    meta, lab = json.load(open(FRAMES / "meta.json")), labels()
    rows = []
    with Pool(24) as pool:
        for row, Y in pool.imap(scan, [(x[0], lab) for x in meta["lidar"]], chunksize=16):
            if Y is not None:
                np.save(OUT / f"points/{row['stamp']}.npy", Y)
            rows.append(row)
    t, d = np.array([r["t"] for r in rows]), np.array([r["dist"] for r in rows])
    good = np.array([r["trust"] for r in rows]) == 1
    for i in np.flatnonzero(good):
        k = good & (np.abs(t - t[i]) < .5)
        if k.sum() < 3 or abs(d[i] - np.median(d[k])) > MAX_JUMP:
            rows[i]["trust"] = 0
    np.savez(OUT / "scans.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print(len(rows), "scans,", sum(np.isfinite(r["dist"]) for r in rows), "with a distance,", sum(r["trust"] for r in rows), "trusted")


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.exit(main())
