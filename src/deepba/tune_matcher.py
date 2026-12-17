"""Pick the matcher settings the paper does not state, on TRAIN sequences only (10 random frames each, as in the test protocol).

Raw matches are computed once per resolution with a very low score cutoff, then filtered in many ways.
  linked      : image pairs in the same connected component (upper bound of RRA)
  truly linked: the same, using only pairs whose median match error under the GT epipolar geometry is < 1 % of the width
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from data import components
from geometry import sampson
from match import load, manifest

root = Path(__file__).resolve().parents[2] / "data/co3dv2"
METHODS = {"magsac": cv2.USAC_MAGSAC, "ransac": cv2.FM_RANSAC}


def raw(recs, side):
    from transformers import EfficientLoFTRForKeypointMatching
    net = EfficientLoFTRForKeypointMatching.from_pretrained("zju-community/efficientloftr").cuda().eval()
    net.config.coarse_matching_threshold = 0.02
    out, bs = [], 12 if side <= 640 else 5
    for r in recs:
        ims = [load(root / f["path"], side) for f in r["frames"]]
        h = -(-max(i.shape[0] for i, _ in ims) // 32) * 32; w = -(-max(i.shape[1] for i, _ in ims) // 32) * 32
        x = np.zeros((len(ims), h, w), np.float32)
        for k, (i, _) in enumerate(ims):
            x[k, :i.shape[0], :i.shape[1]] = i / 255.0
        x = torch.from_numpy(x).cuda()[:, None].expand(-1, 3, -1, -1); pairs = list(itertools.combinations(range(len(ims)), 2)); res = []
        for b in range(0, len(pairs), bs):
            pb = torch.tensor(pairs[b:b + bs])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                o = net(pixel_values=torch.stack([x[pb[:, 0]], x[pb[:, 1]]], 1))
            kp, mt, sc = o.keypoints.float().cpu().numpy(), o.matches.cpu().numpy(), o.matching_scores.float().cpu().numpy()
            for q, (i, j) in enumerate(pb.tolist()):
                ok = mt[q, 0] > -1; p0, p1 = kp[q, 0][ok] * [w, h], kp[q, 1][mt[q, 0][ok]] * [w, h]
                a0, a1 = ims[i][0].shape[::-1], ims[j][0].shape[::-1]; inb = (p0 < a0).all(1) & (p1 < a1).all(1)
                fi, fj = r["frames"][i], r["frames"][j]
                Ri, Rj, ti, tj = (np.array(v, np.float64) for v in (fi["R"], fj["R"], fi["t"], fj["t"])); R = Rj @ Ri.T; t = tj - R @ ti
                T = lambda v: torch.as_tensor(v, dtype=torch.float64); n = int(inb.sum()); A = lambda f: torch.full((n,), f["size"][1] / f["size"][0], dtype=torch.float64)
                e = sampson(T(p0[inb] / a0), T(p1[inb] / a1), T(R).expand(n, 3, 3), T(t).expand(n, 3), torch.full((n,), fi["f"][0] / fi["size"][1], dtype=torch.float64),
                            torch.full((n,), fj["f"][0] / fj["size"][1], dtype=torch.float64), A(fi), A(fj)).numpy()
                res.append((i, j, p0[inb].astype(np.float32), p1[inb].astype(np.float32), sc[q, 0][ok][inb], e))
        out.append((len(ims), res))
    return out


def score(args):
    (n, res), thr, meth, px, mn = args
    cv2.setNumThreads(1); P, G, good, tot = [], [], 0, 0
    for i, j, p0, p1, s, e in res:
        k = s > thr; p0, p1, e = p0[k], p1[k], e[k]
        if len(p0) < mn:
            continue
        if meth != "none":
            _, m = cv2.findFundamentalMat(p0, p1, METHODS[meth], px, 0.9999, 5000)
            if m is None:
                continue
            e = e[m.ravel().astype(bool)]
            if len(e) < mn:
                continue
        P.append((i, j)); good += (e < 5e-3).sum(); tot += len(e)
        if np.median(e) < 1e-2:
            G.append((i, j))
    a, b = np.triu_indices(n, 1); f = lambda Q: (lambda c: (c[a] == c[b]).mean())(components(n, Q))
    return f(P), f(G), len(P), len(G), good, tot


if __name__ == "__main__":
    n = int(sys.argv[1]); sides = [int(x) for x in sys.argv[2].split(",")]
    recs = [r for r in manifest(root) if r["split"] == "train"]
    rng = np.random.default_rng(1); recs = [recs[k] for k in rng.permutation(len(recs))[:n]]
    for r in recs:
        r["frames"] = [r["frames"][k] for k in sorted(rng.choice(len(r["frames"]), 10, replace=False))]
    print("| long side | score | verify | px | linked % | truly linked % | pairs | good pairs | matches within 0.5 % |\n|" + "---|" * 9, flush=True)
    for side in sides:
        R = raw(recs, side); torch.cuda.empty_cache()
        grid = [(t, "magsac", p) for t in (.2, .1, .05, .02) for p in (1, 2, 4)] + [(t, "ransac", p) for t in (.2, .05) for p in (2, 4)] + [(.2, "none", 0), (.05, "none", 0)]
        with ProcessPoolExecutor(24) as ex:
            for t, m, p in grid:
                v = np.array(list(ex.map(score, [(x, t, m, p * side / 640, 50) for x in R], chunksize=2)), float); u = v.mean(0)
                print(f"| {side} | {t} | {m} | {p * side / 640:.1f} | {100 * u[0]:.1f} | {100 * u[1]:.1f} | {u[2]:.1f} | {u[3]:.1f} | {100 * v[:, 4].sum() / v[:, 5].sum():.1f} |", flush=True)
