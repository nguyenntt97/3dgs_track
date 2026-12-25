"""eLoFTR matches + per-pair RANSAC for every image pair of each CO3D sequence -> matches/<split>/<cat>_<seq>.npz.

Matches are stored in the paper's [0,1]^2 per-axis image coordinates. The paper does not state the eLoFTR resolution,
the RANSAC model/threshold or a cap on matches per pair; the values here were picked with tune_matcher.py.
"""
import argparse
import itertools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

cv2.setNumThreads(1)


def manifest(root):
    """Records of all categories downloaded so far (parts/), or manifest.json where there are no parts."""
    parts = sorted((root / "parts").glob("*.json"))
    return [r for p in parts for r in json.load(open(p))] if parts else json.load(open(root / "manifest.json"))


def load(path, long_side):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    H, W = g.shape
    s = long_side / max(H, W)
    h, w = max(32, round(H * s)), max(32, round(W * s))
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR), (H, W)


def verify(p0, p1, thr):
    if len(p0) < 50:
        return None
    _, m = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, thr, 0.9999, 5000)
    return None if m is None or m.sum() < 50 else m.ravel().astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "data/co3dv2")
    ap.add_argument("--long-side", type=int, default=640)
    ap.add_argument("--score", type=float, default=0.2)
    ap.add_argument("--ransac-px", type=float, default=2.0)
    ap.add_argument("--max-matches", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--records", type=Path, default=None, help="use this record list instead of the downloaded manifest")
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--out-split", default=None, help="override output subfolder under matches/ (default: record split)")
    ap.add_argument("--max-gap", type=int, default=0, help="if >0, only match pairs with cyclic frame distance <= max-gap")
    a = ap.parse_args()
    from transformers import EfficientLoFTRForKeypointMatching
    net = EfficientLoFTRForKeypointMatching.from_pretrained("zju-community/efficientloftr").cuda().eval()
    recs = [r for s in a.splits for r in (json.load(open(a.records)) if a.records else manifest(a.root)) if r["split"] == s][:a.limit]
    out_path = lambda r: a.root / "matches" / (a.out_split or r["split"]) / f"{r['category']}_{r['sequence']}.npz"
    todo = [r for r in recs if not out_path(r).exists()]
    pool, t0, npairs = ThreadPoolExecutor(16), time.time(), 0
    bar = tqdm(todo, initial=len(recs) - len(todo), total=len(recs), desc="match", unit="seq", dynamic_ncols=True)
    for n, r in enumerate(bar):
        out = out_path(r)
        ims = list(pool.map(lambda f: load(a.root / f["path"], a.long_side), r["frames"]))
        h = max(i.shape[0] for i, _ in ims); w = max(i.shape[1] for i, _ in ims)
        h, w = -(-h // 32) * 32, -(-w // 32) * 32
        x = np.zeros((len(ims), h, w), np.float32)
        for k, (i, _) in enumerate(ims):
            x[k, :i.shape[0], :i.shape[1]] = i / 255.0
        x = torch.from_numpy(x).cuda()[:, None].expand(-1, 3, -1, -1)
        pairs = list(itertools.combinations(range(len(ims)), 2))
        if a.max_gap > 0:
            nf = len(ims)
            pairs = [(i, j) for i, j in pairs if min(j - i, nf - (j - i)) <= a.max_gap]
        cand = []
        for b in range(0, len(pairs), a.batch):
            pb = torch.tensor(pairs[b:b + a.batch])
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                o = net(pixel_values=torch.stack([x[pb[:, 0]], x[pb[:, 1]]], 1))
            kp, mt, sc = o.keypoints.float().cpu().numpy(), o.matches.cpu().numpy(), o.matching_scores.float().cpu().numpy()
            for q in range(len(pb)):
                ok = (mt[q, 0] > -1) & (sc[q, 0] > a.score)
                p0, p1 = kp[q, 0][ok] * [w, h], kp[q, 1][mt[q, 0][ok]] * [w, h]
                s0, s1 = ims[pb[q, 0]][0].shape, ims[pb[q, 1]][0].shape
                inb = (p0 < [s0[1], s0[0]]).all(1) & (p1 < [s1[1], s1[0]]).all(1)
                cand.append((p0[inb], p1[inb]))
        masks = list(pool.map(lambda c: verify(*c, a.ransac_px), cand))
        rng, P, U, off = np.random.default_rng(0), [], [], [0]
        for (i, j), (p0, p1), m in zip(pairs, cand, masks):
            if m is None:
                continue
            p0, p1 = p0[m], p1[m]
            if len(p0) > a.max_matches:
                k = rng.choice(len(p0), a.max_matches, replace=False)
                p0, p1 = p0[k], p1[k]
            s0, s1 = ims[i][0].shape, ims[j][0].shape
            P.append((i, j)); off.append(off[-1] + len(p0))
            U.append(np.concatenate([p0 / [s0[1], s0[0]], p1 / [s1[1], s1[0]]], 1))
        F = r["frames"]
        hw = np.array([s for _, s in ims], np.float32)
        f_norm = np.array([f["f"][0] / f["size"][1] for f in F], np.float32)          # focal / image width
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, pairs=np.array(P, np.int64).reshape(-1, 2), offsets=np.array(off),
                 uv=np.concatenate(U).astype(np.float32) if U else np.zeros((0, 4), np.float32),
                 R=np.array([f["R"] for f in F], np.float32), t=np.array([f["t"] for f in F], np.float32),
                 f=f_norm, aspect=hw[:, 1] / hw[:, 0], category=r["category"])
        os.replace(tmp, out)
        npairs += len(pairs)
        rate = npairs / max(time.time() - t0, 1e-6)
        bar.set_postfix(pairs=f"{len(P)}/{len(pairs)}", matches=off[-1], rate=f"{rate:.1f}/s")
        if n % 20 == 0 or a.limit:
            tqdm.write(f"[{len(recs) - len(todo) + n + 1}/{len(recs)}] {out.name}: {len(P)}/{len(pairs)} pairs, {off[-1]} matches, {rate:.1f} pairs/s")


if __name__ == "__main__":
    main()
