"""Score a DeepBA checkpoint on the CO3Dv2 10-frame test split. COLMAP / DeepBA reference rows are the paper's Table 1 / 4."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pycolmap
import torch
from tqdm import tqdm

from classical_ba import refine
from data import collate, load_scene, subgraph
from geometry import focal
from metrics import pair_errors, summarize
from model import DeepBA, model_opts, prepare, run
from wandb_log import Logger

ROOT = Path(__file__).resolve().parents[2]
PAPER = {"COLMAP (eLoFTR), paper": (89.7, 83.5, 77.0), "DeepBA, paper": (97.4, 89.2, 78.6),
         "DeepBA + GT focal, paper": (97.5, 90.9, 81.5), "DeepBA + classical BA, paper": (98.0, 91.0, 84.6)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="test_w35", help="test_w35: frames from a 35 %% window, which matches the paper's COLMAP and VGGT rows; test: whole sequence")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None, help="only the first N scenes (quick check)")
    ap.add_argument("--wandb", choices=["online", "offline", "off"], default="off")
    a = ap.parse_args()
    c = torch.load(a.ckpt, weights_only=False); net = DeepBA(**model_opts(c["args"])).cuda().eval(); net.load_state_dict(c["model"])
    rows = {"ours": [], "ours + GT focal": [], "ours + classical BA": []}; names, failed, secs = [], 0, []
    pycolmap.logging.minloglevel = pycolmap.logging.Level.ERROR.value                       # hide harmless solver warnings
    for p in tqdm(sorted((ROOT / "data/co3dv2/matches" / a.split).glob("*.npz"))[:a.limit], desc=f"eval {a.split}", unit="scene", dynamic_ncols=True):
        s = load_scene(p); g0 = subgraph(s); names.append(p.stem); n = len(s["R"])
        if g0 is None:                                   # no verified pair at all: zero credit
            for r in rows.values():
                r.append(summarize(*(np.full(n * (n - 1) // 2, np.inf),) * 2))
            continue
        g = prepare(collate([g0])); score = lambda R, t: summarize(*pair_errors(R, t, g0["R"], g0["t"]))
        torch.cuda.synchronize(); t0 = time.time(); st = run(net, g, a.K); torch.cuda.synchronize(); secs.append(time.time() - t0)
        R, t, f = st["R"].cpu().numpy(), st["t"].cpu().numpy(), focal(st["phi"]).cpu().numpy()
        rows["ours"].append(score(R, t))
        q = run(net, g, a.K, gt_focal=True); rows["ours + GT focal"].append(score(q["R"].cpu(), q["t"].cpu()))
        b = refine(g0, R, t, f); failed += b is None
        rows["ours + classical BA"].append(score(*b[:2]) if b else rows["ours"][-1])
    keys = ["RRA@15", "RTA@15", "AUC@30"]; mean = {k: [float(np.mean([x[m] for x in v])) for m in keys] for k, v in rows.items()}
    print(f"{len(names)} scenes, step {c['step']}, {np.mean(secs):.2f} s/scene, classical BA kept the input on {failed} scenes")
    print("| | " + " | ".join(keys) + " |\n|---|---|---|---|")
    for k, v in {**mean, **PAPER}.items():
        print(f"| {k} | " + " | ".join(f"{x:.1f}" for x in v) + " |")
    wb = Logger(a.ckpt.parent, mode=a.wandb, name=c["args"].get("name")); wb.table(a.split, {**mean, **PAPER}, keys, mean); wb.finish()
    json.dump(dict(mean=mean, scenes={n: {k: v[i] for k, v in rows.items()} for i, n in enumerate(names)}), open(a.ckpt.parent / f"eval_{a.split}.json", "w"), indent=1)
