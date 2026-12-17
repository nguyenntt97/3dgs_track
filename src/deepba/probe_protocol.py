"""Which frame sampling reproduces the VGGT row of the DeepBA paper? Scores VGGT-1B on 10 random frames drawn from a
contiguous window covering a given fraction of each test sequence (dense_test.json, 40 evenly spaced frames)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/vggt"))
from metrics import pair_errors, summarize  # noqa: E402


def draw(nf, frac, rng, n=10):
    L = max(n, round(nf * frac)); a = rng.integers(0, nf - L + 1)
    return np.sort(a + rng.choice(L, n, replace=False))


if __name__ == "__main__":
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    root = Path(__file__).resolve().parents[2] / "data/co3dv2"; recs = json.load(open(root / "dense_test.json"))
    net = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
    print("| window | RRA@15 | RTA@15 | AUC@30 | median pair angle | median widest gap |\n|---|---|---|---|---|---|")
    for frac in (1.0, .75, .5, .35, .25):
        rng = np.random.default_rng(0); S, A, G = [], [], []
        for r in recs:
            F = [r["frames"][k] for k in draw(len(r["frames"]), frac, rng)]
            R, t = np.array([f["R"] for f in F]), np.array([f["t"] for f in F])
            x = load_and_preprocess_images([str(root / f["path"]) for f in F], mode="pad").cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                tok, _ = net.aggregator(x[None])
            with torch.inference_mode():
                E, _ = pose_encoding_to_extri_intri(net.camera_head([None if y is None else y.float() for y in tok])[-1], x.shape[-2:])
            E = E[0].float().cpu().numpy(); S.append(summarize(*pair_errors(E[:, :, :3], E[:, :, 3], R, t)))
            a = np.degrees(np.arccos(np.clip((np.einsum("aij,bij->ab", R, R) - 1) / 2, -1, 1))); A.append(np.median(a[np.triu_indices(10, 1)])); G.append((a + 999 * np.eye(10)).min(1).max())
        print(f"| {frac:.2f} | " + " | ".join(f"{np.mean([s[k] for s in S]):.1f}" for k in S[0]) + f" | {np.median(A):.0f} | {np.median(G):.0f} |", flush=True)
    print("DeepBA paper, VGGT: 99.3 | 92.1 | 85.1.  VGGT paper (10 random frames): AUC@30 88.2")
