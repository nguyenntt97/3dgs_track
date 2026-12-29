"""Frame list for TPT-Bench 0015: which frames are scored, the person's box, and which body parts are in view.

Usage: python tpt_frames.py       (after tpt_truth.py)
Writes truth/frames.npz with one row per color frame. The box is the dataset's label, moved from the panorama to the color image with the
true range, because the two cameras are 34 cm apart. It may only be used to choose the target among detections or to crop.
"""
import json

import cv2
import numpy as np

from tpt_truth import FRAMES, H, OUT, R_PANO, T_PANO, W, labels

BLOCK = 10.0  # s. Blocks alternate between dev and test; one block is kept for the person's own bone lengths
REGISTER = 12
WARM_UP = 1.0  # s at the start of each block that is not scored, because trackers need past frames
HIP = 1.0  # m above the floor: "legs only" hides everything higher
DARK = 25  # median gray value on the person


def main():
    meta = json.load(open(FRAMES / "meta.json"))
    K = np.array(meta["info"]["color"]["K"])
    s = np.load(OUT / "scans.npz")
    good = np.flatnonzero(s["trust"] == 1)
    ts, ds = s["t"][good], s["dist"][good]
    tl, box, state = labels()
    stamp = np.array(meta["color"])
    t = stamp / 1e9
    N = len(t)
    f = dict(stamp=stamp, t=t - t[0], scan=np.full(N, -1), range=np.full(N, np.nan), box=np.full((N, 4), np.nan), state=np.full(N, -1),
             hip_row=np.full(N, np.nan), top_seen=np.full(N, np.nan), bottom_seen=np.full(N, np.nan), gray=np.full(N, np.nan),
             in_view=np.zeros(N, bool))
    f["block"] = (f["t"] // BLOCK).astype(int)
    f["role"] = np.where(f["block"] == REGISTER, "register", np.where(f["block"] % 2 == 0, "dev", "test"))
    f["warm_up"] = f["t"] % BLOCK < WARM_UP
    # each scan belongs to the color frame closest in time
    for i in np.flatnonzero(np.isfinite(s["dist"])):
        j = np.abs(t - s["t"][i]).argmin()
        if abs(t[j] - s["t"][i]) < .02:
            f["scan"][j] = i
    for j in range(N):
        i = np.abs(tl - t[j]).argmin()
        if abs(tl[i] - t[j]) > .05:
            continue
        f["state"][j] = state[i]
        k = np.searchsorted(ts, t[j])
        if not state[i] or k == 0 or k == len(ts) or ts[k] - ts[k - 1] > 1.0:
            continue
        d = np.interp(t[j], ts, ds)
        f["range"][j] = d
        u = (box[i, 0] + np.array([0, .5, 1]) * box[i, 2]) / W * 2 * np.pi - np.pi
        v = (box[i, 1] + np.array([0, 1]) * box[i, 3]) / H * np.pi - np.pi / 2
        az, el = np.meshgrid(u, v)
        P = np.stack([np.sin(az), np.tan(el), np.cos(az)], -1).reshape(-1, 3) * d
        for _ in range(3):  # points at the true range from the color camera, not from the panorama
            X = (P - T_PANO) @ R_PANO
            P *= (d / np.hypot(X[:, 0], X[:, 2]))[:, None]
        X = (P - T_PANO) @ R_PANO
        if (X[:, 2] < .1).any():
            continue
        q = X @ K.T
        q = q[:, :2] / q[:, 2:]
        b = np.r_[q.min(0), q.max(0)]
        f["box"][j] = b
        uc = (b[0] + b[2]) / 2
        f["in_view"][j] = 0 < uc < 640
        n = s["plane"][np.abs(s["t"] - t[j]).argmin()]
        x = (uc - K[0, 2]) / K[0, 0]
        z = d / np.hypot(x, 1)
        height = lambda row: z * np.array([x, (row - K[1, 2]) / K[1, 1], 1]) @ n[:3] + n[3]
        f["top_seen"][j], f["bottom_seen"][j] = height(0), height(359)
        f["hip_row"][j] = K[1, 2] + K[1, 1] * ((HIP - n[3]) / z - n[0] * x - n[2]) / n[1]
        if f["scan"][j] >= 0:
            Y = np.load(OUT / f"points/{s['stamp'][f['scan'][j]]}.npy")
            p = Y[Y[:, 2] > .2] @ K.T
            p = np.round(p[:, :2] / p[:, 2:]).astype(int)
            p = p[(p >= 0).all(1) & (p[:, 0] < 640) & (p[:, 1] < 360)]
            if len(p) >= 20:
                f["gray"][j] = np.median(cv2.imread(str(FRAMES / f"color/{stamp[j]}.jpg"), 0)[p[:, 1], p[:, 0]])
    trusted = (f["scan"] >= 0) & (s["trust"][f["scan"]] == 1)
    f["scored"] = trusted & f["in_view"] & np.isfinite(f["gray"]) & ~f["warm_up"] & (f["role"] != "register")
    np.savez(OUT / "frames.npz", **f)

    print(f"{N} frames, label says visible in {(f['state'] > 0).sum()}, person in the color image in {f['in_view'].sum()}, scored {f['scored'].sum()}")
    print("| Range (m) | Dev | Test | Test: head cut off | Test: seen only up to the hips | Test: dark |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
    for a, b in ((.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 5), (5, 9), (.5, 9)):
        k = f["scored"] & (f["range"] >= a) & (f["range"] < b)
        e = k & (f["role"] == "test")
        print(f"| {a}–{b} | {(k & (f['role'] == 'dev')).sum()} | {e.sum()} | {(e & (f['top_seen'] < 1.5)).sum()} | {(e & (f['top_seen'] < HIP)).sum()} | {(e & (f['gray'] < DARK)).sum()} |")


if __name__ == "__main__":
    main()
