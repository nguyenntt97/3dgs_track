"""Graphs of cameras + matches. A batch is a disjoint union of scene graphs."""
from pathlib import Path

import numpy as np
import torch


def components(n, pairs):
    p = list(range(n))
    def find(x):
        while p[x] != x:
            p[x] = p[p[x]]; x = p[x]
        return x
    for i, j in pairs:
        p[find(i)] = find(j)
    return np.array([find(i) for i in range(n)])


def load_scene(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files} | {"name": Path(path).stem}


def subgraph(s, cams=None, rng=None, max_matches=None):
    """Restrict a scene to `cams` (in order) and relabel them; optionally subsample the matches per pair."""
    n = len(s["R"])
    cams = np.arange(n) if cams is None else np.asarray(cams)
    new = np.full(n, -1); new[cams] = np.arange(len(cams))
    P, uv, pid = [], [], []
    for k, (i, j) in enumerate(s["pairs"]):
        if new[i] < 0 or new[j] < 0:
            continue
        m = s["uv"][s["offsets"][k]:s["offsets"][k + 1]]
        if max_matches and len(m) > max_matches:
            m = m[rng.choice(len(m), max_matches, replace=False)]
        i, j = new[i], new[j]
        if rng is not None and rng.random() < 0.5:        # the stored direction of a pair is arbitrary
            i, j, m = j, i, m[:, [2, 3, 0, 1]]
        pid.append(np.full(len(m), len(P))); P.append((i, j)); uv.append(m)
    if not P:
        return None
    return dict(pairs=np.array(P), uv=np.concatenate(uv), pid=np.concatenate(pid), R=s["R"][cams], t=s["t"][cams],
                f=s["f"][cams], aspect=s["aspect"][cams])


def sample_train(s, rng, lo=4, hi=16, max_matches=512):
    """Random connected camera subset of a scene."""
    n = len(s["R"])
    for _ in range(5):
        k = rng.integers(lo, min(hi, n) + 1)
        if rng.random() < 0.5:                            # neighbouring frames (narrow baselines) or a spread-out subset
            a = rng.integers(0, n - k + 1); cams = a + rng.permutation(k)
        else:
            cams = rng.permutation(n)[:k]
        g = subgraph(s, cams)
        if g is None:
            continue
        c = components(len(g["R"]), g["pairs"])
        keep = np.where(c == np.bincount(c).argmax())[0]
        if len(keep) >= 3:
            g["offsets"] = np.concatenate([[0], np.cumsum(np.bincount(g["pid"], minlength=len(g["pairs"])))])
            return subgraph(g, keep, rng, max_matches)
    return None


def collate(graphs, device="cuda"):
    nc = np.cumsum([0] + [len(g["R"]) for g in graphs]); npair = np.cumsum([0] + [len(g["pairs"]) for g in graphs])
    cat = lambda k, dt, off=None: torch.from_numpy(np.concatenate(
        [g[k] + (0 if off is None else off[n]) for n, g in enumerate(graphs)])).to(device, dt, non_blocking=True)
    return dict(pairs=cat("pairs", torch.long, nc), pid=cat("pid", torch.long, npair), uv=cat("uv", torch.float32),
                R=cat("R", torch.float32), t=cat("t", torch.float32), f=cat("f", torch.float32),
                aspect=cat("aspect", torch.float32), cam_off=nc)
