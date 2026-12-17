"""Share of truly linked image pairs per frame window on the test sequences (same draws as probe_protocol.py).
COLMAP cannot place a camera without correct links, so its paper score (RRA@15 89.7) needs at least about that many."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from probe_protocol import draw
from tune_matcher import raw, root, score

if __name__ == "__main__":
    recs = json.load(open(root / "dense_test.json"))[::2]
    print(f"{len(recs)} scenes\n| window | linked % | truly linked % | pairs | good pairs |\n|---|---|---|---|---|", flush=True)
    for frac in (1.0, .75, .5, .35, .25):
        rng = np.random.default_rng(0)
        q = [dict(r, frames=[r["frames"][k] for k in draw(len(r["frames"]), frac, rng)]) for r in recs]
        with ProcessPoolExecutor(16) as ex:
            u = np.mean(list(ex.map(score, [(x, .2, "magsac", 2, 50) for x in raw(q, 640)])), 0)
        print(f"| {frac:.2f} | {100 * u[0]:.1f} | {100 * u[1]:.1f} | {u[2]:.1f} | {u[3]:.1f} |", flush=True)
