#!/usr/bin/env python3
"""Put DMap's windows into the trajectory's world: one similarity per window, then average the overlapping corrections.

Each window's scale, origin and orientation come from the ba_sync.py poses of the same images, so DMap only changes
the relative poses inside a window. Images of one window are weighted down towards its ends (linear ramp).
Held-out images (never shown to DMap) get the trajectory pose plus the interpolated correction.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from ba_common import read_dataset, slot_ts, stream_of  # noqa: E402


def fit_sim3(src, dst):
    """s, R, t with s*R*src + t ~ dst for camera poses (centres and orientations together, robust)."""
    R0 = Rotation.from_matrix(np.einsum("nij,nkj->nik", dst[:, :3, :3], src[:, :3, :3])).mean()
    a = src[:, :3, 3] - src[:, :3, 3].mean(0)
    b = dst[:, :3, 3] - dst[:, :3, 3].mean(0)
    s0 = (b * R0.apply(a)).sum() / (a * a).sum()
    t0 = dst[:, :3, 3].mean(0) - s0 * R0.apply(src[:, :3, 3].mean(0))

    def f(x):
        R = Rotation.from_rotvec(x[:3]) * R0
        rot = (Rotation.from_matrix(dst[:, :3, :3]).inv() * R * Rotation.from_matrix(src[:, :3, :3])).as_rotvec()
        pos = s0 * np.exp(x[3]) * R.apply(src[:, :3, 3]) + t0 + x[4:] - dst[:, :3, 3]
        return np.r_[rot.ravel() / np.radians(0.04), pos.ravel() / 0.002]

    x = least_squares(f, np.zeros(7), loss="soft_l1").x
    return s0 * np.exp(x[3]), (Rotation.from_rotvec(x[:3]) * R0).as_matrix(), t0 + x[4:]


def load(d):
    z = np.load(d / "poses.npz")
    P = np.tile(np.eye(4), (len(z["names"]), 1, 1))
    P[:, :3, :3] = z["world_from_cam"][:, :9].reshape(-1, 3, 3)
    P[:, :3, 3] = z["world_from_cam"][:, 9:]
    return [Path(str(n)).name for n in z["names"]], P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ba", type=Path, required=True)
    ap.add_argument("--dmap", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    _, images = read_dataset(a.ba / "dataset")
    base = {im["name"]: im["c2w"] for im in images if stream_of(im["name"]) != "gopro"}
    acc, sims = {}, {}
    for d in sorted(a.dmap.glob("w*")):
        if not (d / "poses.npz").exists():
            continue
        names, P = load(d)
        B = np.stack([base[n] for n in names])
        s, R, t = fit_sim3(P, B)
        sims[d.name] = dict(s=float(s), R=R.tolist(), t=t.tolist())
        P[:, :3, 3] = s * P[:, :3, 3] @ R.T + t
        P[:, :3, :3] = R @ P[:, :3, :3]
        dr = Rotation.from_matrix(P[:, :3, :3] @ B[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
        dp = P[:, :3, 3] - B[:, :3, 3]
        ts = np.array([slot_ts(n) for n in names])
        u = (ts - ts.min()) / (ts.max() - ts.min())
        for n, x, y, w in zip(names, dr, dp, np.minimum(u, 1 - u) + 0.02):
            acc.setdefault(n, []).append((w, *x, *y))
        print(f"{d.name}: {len(names)} images, change {np.degrees(np.median(np.linalg.norm(dr, axis=1))):.3f} deg "
              f"{1000 * np.median(np.linalg.norm(dp, axis=1)):.1f} mm, p90 {1000 * np.percentile(np.linalg.norm(dp, axis=1), 90):.1f} mm")
    corr = {n: (np.array(v)[:, 0] @ np.array(v)[:, 1:]) / np.array(v)[:, 0].sum() for n, v in acc.items()}
    out = {}
    for s in ("left", "right"):
        k = sorted((n for n in corr if stream_of(n) == s), key=slot_ts)
        tk, C = np.array([slot_ts(n) for n in k], float), np.stack([corr[n] for n in k])
        for n, c2w in base.items():
            if stream_of(n) != s or not tk[0] - 300 <= slot_ts(n) <= tk[-1] + 300:
                continue
            x = np.array([np.interp(slot_ts(n), tk, C[:, i]) for i in range(6)])
            c = c2w.copy()
            c[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix() @ c[:3, :3]
            c[:3, 3] += x[3:]
            out[n] = c
    np.savez(a.out / "poses.npz", names=np.array(list(out)), c2w=np.stack(list(out.values())))
    (a.out / "windows.json").write_text(json.dumps(sims))


if __name__ == "__main__":
    main()
