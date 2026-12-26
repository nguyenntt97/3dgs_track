#!/usr/bin/env python3
"""Level B: reprojection error on held-out frames whose pose is predicted from trajectory, clock and extrinsics.

All variants are compared on the same observations (those whose 3D point survived in every variant). Confidence
intervals resample 5 s blocks of time, since neighbouring frames are not independent.

  python score_geometry.py --ba data/preprocessing_benchmark/ba --variants V0 V1 --out outputs/preprocessing_benchmark
"""

import argparse
import json
import sys
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from ba_common import slot_ts, stream_of  # noqa: E402


def boot(df, col_a, col_b, n=1000, seed=0):
    """95% interval of median(b) - median(a), resampling 5 s blocks."""
    rng = np.random.default_rng(seed)
    g = [x[[col_a, col_b]].to_numpy() for _, x in df.groupby("block5s")]
    d = []
    for _ in range(n):
        s = np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])
        m = np.median(s, axis=0)
        d.append(m[1] - m[0])
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ba", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--split", type=Path, default=ROOT / "experiments/static_scene/studies/preprocessing_benchmark/split_oic_5f_ais_seq1.json")
    ap.add_argument("--timing", type=Path, default=ROOT / "data/preprocessing_benchmark/prep/timing.json")
    ap.add_argument("--traj", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_ba/quest_traj.npz")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    H = {v: np.load(a.ba / v / "holdout_obs.npz") for v in a.variants}
    common = reduce(np.intersect1d, [h["obs_id"] for h in H.values()])
    d0 = H[a.variants[0]]
    o = np.argsort(d0["obs_id"])
    pick = o[np.searchsorted(d0["obs_id"][o], common)]
    df = pd.DataFrame(dict(image=d0["image_names"][d0["image"][pick]].astype(str)))
    for v, h in H.items():
        o = np.argsort(h["obs_id"])
        df[v] = h["err"][o[np.searchsorted(h["obs_id"][o], common)]]
    df["stream"] = df.image.map(stream_of)
    df["t"] = df.image.map(slot_ts)
    df["split"] = df.image.map(json.loads(a.split.read_text())["images"])
    df["block5s"] = (df.t - df.t.min()) // 5000
    tr = np.load(a.traj)
    R = tr["c2w_left"][:, :3, :3]
    w = np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", R[:-3], R[3:])).magnitude()) / (tr["t_ms"][3:] - tr["t_ms"][:-3]) * 1000
    df["deg_s"] = np.interp(df.t, 0.5 * (tr["t_ms"][3:] + tr["t_ms"][:-3]), w)
    fr = json.loads(a.timing.read_text())["frames"]
    df["repeat"] = [s == "gopro" and fr[str(t)]["index"] != fr[str(t)]["first_copy"] for s, t in zip(df.stream, df.t)]

    rows = []

    def add(group, sub):
        if len(sub) < 200:
            return
        r = dict(group=group, images=sub.image.nunique(), n_obs=len(sub))
        for v in a.variants:
            r[f"{v} p50"], r[f"{v} p90"] = np.percentile(sub[v], [50, 90])
        for v in a.variants[1:]:
            lo, hi = boot(sub, a.variants[0], v)
            r[f"{v}-{a.variants[0]} p50 95% CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
        rows.append(r)

    for s in ("gopro", "left", "right"):
        x = df[df.stream == s]
        add(s, x)
        for sp in ("interleaved", "block"):
            add(f"{s} / {sp}", x[x.split == sp])
        if s == "gopro":
            for lo, hi in ((0, 10), (10, 25), (25, 45), (45, 1e9)):
                add(f"{s} / {lo:g}-{hi:g} deg/s", x[(x.deg_s >= lo) & (x.deg_s < hi)])
            add("gopro / first copies", x[~x.repeat])
            add("gopro / repeated copies", x[x.repeat])
    res = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / "levelB_geometry.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
