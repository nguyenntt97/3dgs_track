"""Paths, dataset list and the shared prediction format.

A prediction is <WORK>/pred/<arm>/<dataset>/<seq>.npz on the grid GGPT evaluates on (518 px wide):
  w2c (N,3,4), K (N,3,3) [first pixel centre at (0,0)], pts (N,H,W,3) world points, mask (N,H,W),
  time_s, peak_gib
Bulky files live in WORK (data drive); tables and figures go to OUT.
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
WORK = Path(os.environ.get("DMAP_GGPT_WORK", (ROOT / "data").resolve() / "dmap_vs_ggpt"))
OUT = Path(os.environ.get("DMAP_GGPT_OUT", ROOT / "outputs" / "dmap_vs_ggpt"))
EVAL = WORK / "GGPT_eval"
GGPT, DMAP = WORK / "code" / "ggpt", WORK / "code" / "dmap"
IND = [f"{d}_{n}views" for d in ("eth3d", "tandt", "scannetpp") for n in (4, 8, 16)]
DATASETS = IND + ["4ddress", "mvdvrk"]


def dataset_root(name):
    if name in IND:
        d, n = name.removesuffix("views").rsplit("_", 1)
        return EVAL / "ind_data" / d / n
    return EVAL / "ood_data" / name


def sequences(name, limit=None):
    """Sorted sequence names; `limit` keeps an evenly spaced subset."""
    s = sorted(p.name for p in dataset_root(name).iterdir() if (p / "images").is_dir())
    if limit and limit < len(s):
        s = [s[i] for i in np.linspace(0, len(s) - 1, limit).round().astype(int)]
    return s


def pred_path(arm, dataset, seq):
    return WORK / "pred" / arm / dataset / f"{seq}.npz"


def save_pred(arm, dataset, seq, w2c, K, pts, mask, time_s, peak_gib, **extra):
    p = pred_path(arm, dataset, seq)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, w2c=np.asarray(w2c, np.float64)[:, :3, :4], K=np.asarray(K, np.float64),
             pts=np.asarray(pts, np.float32), mask=np.asarray(mask, bool), time_s=time_s, peak_gib=peak_gib, **extra)
    tmp.replace(p)


def add_args(ap):
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--limit", type=int, default=None, help="sequences per dataset, evenly spaced (default: all)")
    ap.add_argument("--overwrite", action="store_true")
    return ap
