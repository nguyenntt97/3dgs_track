#!/usr/bin/env python3
"""Stage 2: GoPro time offset from its gyroscope and the headset's rotation, without using any image.

The two devices are rigidly attached, so their body-frame angular velocities differ only by a fixed rotation and a
time shift. For each candidate shift the best rotation is solved in closed form (Kabsch); the shift with the smallest
residual wins. The result has the sign of ba_sync.py's GoPro offset: true time = chirp-sync time + offset.

It is a starting value and an independent check for ba_sync.py, not a replacement: gyro and video clocks inside the
GoPro can differ, and video timestamps may mark the start rather than the middle of the exposure.

  python src/preprocess/sync_gyro.py --recording data/input/X/quest/seq1 --video data/input/X/gopro/seq1.MP4 --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.gpmf import read_gpmf  # noqa: E402

GRID_MS = 5.0


def headset_rate(recording: Path):
    """Body-frame angular velocity (rad/s) of the headset at interval midpoints (unix ms)."""
    d = np.genfromtxt(recording / "hmd_poses.csv", delimiter=",", names=True)
    unix, ovr = d["unix_time"], d["ovr_timestamp"]
    c = np.polyfit(ovr - ovr[0], unix - unix[0], 1)  # the OVR clock has sub-ms stamps, unix ms are rounded
    t = unix[0] + np.polyval(c, ovr - ovr[0])
    keep = np.concatenate([[True], np.diff(t) > 1.0])
    t = t[keep]
    q = Rotation.from_quat(np.stack([d[f"rot_{x}"] for x in "xyzw"], 1)[keep])
    w = (q[:-1].inv() * q[1:]).as_rotvec() / (np.diff(t)[:, None] / 1000.0)
    return 0.5 * (t[1:] + t[:-1]), w * np.array([-1.0, -1.0, 1.0])  # Unity left-handed -> right-handed


def gyro_offset(t_h, w_h, t_g, w_g, search_ms=(-2000.0, 2000.0), lowpass_hz=8.0, parts=8):
    """t_h, t_g in ms. Returns dict(offset_ms, parts_ms, spread_ms, drift_ppm, residual_ratio, R_headset_from_gyro)."""
    lp = lambda x, fs: sosfiltfilt(butter(4, lowpass_hz, fs=fs, output="sos"), x, axis=0)  # noqa: E731
    g = lp(w_g, 1000.0 / np.median(np.diff(t_g)))
    margin = 200.0
    grid = np.arange(t_h[0] + margin, t_h[-1] - margin, GRID_MS)
    h = lp(np.stack([np.interp(grid, t_h, w_h[:, i]) for i in range(3)], 1), 1000.0 / GRID_MS)

    def fit(lag, sel):
        tq = grid[sel] - lag
        inside = (tq > t_g[0]) & (tq < t_g[-1])
        G = np.stack([np.interp(tq[inside], t_g, g[:, i]) for i in range(3)], 1)
        H = h[sel][inside]
        G, H = G - G.mean(0), H - H.mean(0)
        U, _, Vt = np.linalg.svd(G.T @ H)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        return ((G @ R - H) ** 2).sum(1).mean() / (H ** 2).sum(1).mean(), R.T

    def refine(l0, sel, half):
        ls = np.arange(l0 - half, l0 + half + 0.5, 2.0)
        c = np.array([fit(l, sel)[0] for l in ls])
        i = int(np.clip(c.argmin(), 1, len(ls) - 2))
        a, b, cc = c[i - 1], c[i], c[i + 1]
        return ls[i] + 2.0 * 0.5 * (a - cc) / (a - 2 * b + cc)

    everything = np.arange(len(grid))
    thin = everything[::4]
    coarse = np.arange(search_ms[0], search_ms[1] + 1, 10.0)
    cost = np.array([fit(l, thin)[0] for l in coarse])
    best = refine(coarse[cost.argmin()], everything, 14.0)
    ch = np.array_split(everything, parts)
    pm = np.array([refine(best, s, 20.0) for s in ch])
    tc = np.array([grid[s].mean() for s in ch])
    c0, R = fit(best, everything)
    far = np.abs(coarse - best) > 150
    line = np.polyfit(tc - tc.mean(), pm, 1)  # drift; the spread is what is left after it
    return dict(offset_ms=float(best), parts_ms=[float(x) for x in pm],
                spread_ms=float((pm - np.polyval(line, tc - tc.mean())).std(ddof=2)),
                drift_ppm=float(line[0] * 1e6), residual_ratio=float(np.sqrt(c0)),
                runner_up_ratio=float(np.sqrt(cost[far].min())), R_headset_from_gyro=R.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-spread-ms", type=float, default=2.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sync = json.loads((a.recording / "gopro_sync.json").read_text())
    t, w = read_gpmf(a.video, ("GYRO",))["GYRO"]
    t_g = sync["unix0_ms"] + (t - sync["offset_s"]) / sync["rate"] * 1000.0
    r = gyro_offset(*headset_rate(a.recording), t_g, w)
    r["checks"] = dict(spread_ok=r["spread_ms"] <= a.max_spread_ms, unambiguous=r["residual_ratio"] < 0.5 * r["runner_up_ratio"])
    (a.out / "sync_gyro.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
    if not all(r["checks"].values()):
        sys.exit("[sync] FAILED: " + ", ".join(k for k, v in r["checks"].items() if not v))


if __name__ == "__main__":
    main()
