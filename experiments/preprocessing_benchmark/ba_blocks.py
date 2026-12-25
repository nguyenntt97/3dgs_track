"""Confidence interval of a paired difference between two variants, resampling 5 s blocks of time."""

import numpy as np


def paired_ci(df, a, b, metric, n=2000, seed=0):
    p = df.pivot_table(index="image", columns="variant", values=metric, aggfunc="mean")[[a, b]].dropna()
    t = np.array([int(i.split("_")[1].split(".")[0]) for i in p.index])
    d, blk = (p[b] - p[a]).to_numpy(), (t - t.min()) // 5000
    g = [d[blk == k] for k in np.unique(blk)]
    rng = np.random.default_rng(seed)
    s = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(n)]
    return np.percentile(s, [2.5, 97.5])
