"""Two diagnostics of a trained DeepBA checkpoint on a test split.

1. Accuracy against the refinement iteration (paper Appendix E: rises, then saturates within ~30 iterations).
2. Start from the ground truth: a refiner that has learned a contraction should barely move it.
   GT start = GT poses (translations rescaled so the mean camera z of the world origin is 1), GT log-FOV and
   relative poses, constant log-depth per camera = that camera's z of the origin (CO3D objects sit near the origin).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data import collate, load_scene, subgraph
from metrics import pair_errors, summarize
from model import DeepBA, detach, gt_terms, init_state, model_opts, prepare, update

ROOT = Path(__file__).resolve().parents[2]
KS = (0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200)


def gt_state(g):
    gt = gt_terms(g); s = init_state(g)
    sc = 1 / g["t"][:, 2].mean().clamp_min(1e-6)
    s.update(R=g["R"].clone(), t=g["t"] * sc, phi=gt["phi"].clone(), Rr=gt["R"].clone(), tr=gt["t"].clone(),
             D=torch.log((g["t"][:, 2] * sc).clamp_min(1e-3))[:, None, None].expand(-1, 32, 32).contiguous())
    return s


@torch.no_grad()
def trajectory(net, g, g0, s, K):
    out = {}
    for k in range(K + 1):
        if k in KS:
            out[k] = summarize(*pair_errors(s["R"].cpu(), s["t"].cpu(), g0["R"], g0["t"]))
        if k == K:
            break
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = net(s, g)
        s = detach(update(s, d))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, nargs="+", required=True)
    ap.add_argument("--split", default="test_w35")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--out", type=Path, default=None, help="json with the curves")
    a = ap.parse_args()
    files = sorted((ROOT / "data/co3dv2/matches" / a.split).glob("*.npz"))[:a.limit]
    res = {}
    for ck in a.ckpt:
        c = torch.load(ck, weights_only=False); net = DeepBA(**model_opts(c["args"])).cuda().eval(); net.load_state_dict(c["model"])
        cur = {"identity start": [], "GT start": []}
        for p in tqdm(files, desc=f"{ck.parent.name} step {c['step']}", unit="scene", dynamic_ncols=True):
            g0 = subgraph(load_scene(p))
            if g0 is None:
                continue
            g = prepare(collate([g0]))
            cur["identity start"].append(trajectory(net, g, g0, init_state(g), a.K))
            cur["GT start"].append(trajectory(net, g, g0, gt_state(g), a.K))
        name = f"{ck.parent.name} @ {c['step']}"; res[name] = {}
        print(f"\n{name}, {len(cur['GT start'])} scenes of {a.split}: AUC@30 (RRA@15) after k iterations")
        print("start          " + "".join(f"{k:>12}" for k in KS))
        for start, rows in cur.items():
            m = {k: [float(np.mean([r[k][x] for r in rows])) for x in ("AUC@30", "RRA@15", "RTA@15")] for k in KS}
            res[name][start] = m
            print(f"{start:<15}" + "".join(f"{m[k][0]:6.1f} ({m[k][1]:3.0f})" for k in KS))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
