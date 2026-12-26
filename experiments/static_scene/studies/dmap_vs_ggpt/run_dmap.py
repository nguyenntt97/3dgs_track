"""DMap (env dmap) with the paper's VGGT-Omega backbone: matching, dense BA, frozen-pose depth fusion.

Settings: the authors' benchmarks/configs/eth3d_hr.yaml plus the dense stage (run_scene(dense=True)), which needs HR.
Arms written: omega (network output alone), dmap.
The images reach DMap through links, so it never sees the ground truth.
"""
import argparse
import gc
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from common import DMAP, WORK, add_args, dataset_root, pred_path, save_pred, sequences


def grid_hw(image_wh, width=518):
    w, h = image_wh
    return round(width * h / w / 14) * 14, width


def to_grid(depth, w2c, K, image_wh):
    """Depth (N,h,w) and pixel intrinsics (first pixel centre at 0.5) -> points on GGPT's grid.
    Depth is resampled with nearest-exact, exactly as GGPT resamples the ground-truth depth."""
    H, W = grid_hw(image_wh)
    d = torch.nn.functional.interpolate(torch.as_tensor(np.asarray(depth, np.float32))[:, None], size=(H, W),
                                        mode="nearest-exact")[:, 0].double().numpy()
    K = np.array(K, np.float64)
    K[:, 0] *= W / image_wh[0]
    K[:, 1] *= H / image_wh[1]
    K[:, :2, 2] -= 0.5
    v, u = np.mgrid[:H, :W].astype(np.float64)
    ok = np.isfinite(d) & (d > 0)
    d = np.where(ok, d, 0)
    x = (u[None] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * d
    y = (v[None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * d
    R, t = w2c[:, :3, :3], w2c[:, :3, 3]
    pts = np.einsum("nji,nhwj->nhwi", R, np.stack([x, y, d], -1) - t[:, None, None])
    return pts, ok, K


def main():
    a = add_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    sys.path.insert(0, str(DMAP))
    import dmap.depth.scene as dense_scene
    from benchmarks.config import load
    from dmap.ba import DenseSolver, read_sparse_model
    from dmap.eval.metrics import cam_from_world
    from dmap.pipeline import frontend
    from dmap.pipeline.scene import fit_photos, load_front_end, run_scene
    from PIL import Image

    p = load(DMAP / "benchmarks/configs/eth3d_hr.yaml", overrides=["data.images=images"]).pipeline
    links = WORK / "dmap_input"
    todo = {}
    for ds in a.datasets:
        for seq in sequences(ds, a.limit):
            if a.overwrite or not pred_path("dmap", ds, seq).exists():
                (links / ds / seq).mkdir(parents=True, exist_ok=True)
                link = links / ds / seq / "images"
                if not link.is_symlink():
                    link.symlink_to(dataset_root(ds) / seq / "images")
                todo.setdefault(ds, []).append(seq)
    if not todo:
        print("all sequences done"); return
    sizes = []
    for ds, seqs in todo.items():
        for s in seqs:
            f = sorted((links / ds / s / "images").iterdir())
            sizes.append((len(f), Image.open(f[0]).size))
    p = fit_photos(p, frontend.resolve(p.trunk), sizes, None, "cuda")
    w = WORK / "weights"
    fe = load_front_end(p, trunk_weights=w / "vggt_omega_1b_512.pt", matcher_weights=w / "dmap_vggt_omega.pt",
                        refiner_weights=w / "romaomega.pth", device="cuda", trunk=p.trunk, refiner_compile="max-autotune")
    solver = DenseSolver(p.ba, device="cuda")

    # Keep the network's own depth and cameras, which run_scene does not write out.
    seen, original = {}, dense_scene.run_dense_scene

    def spy(output, solved, *args, **kw):
        m = read_sparse_model(output.sparse_dir)
        seen["init"] = (list(output.names), output.depth.float().cpu().numpy(), cam_from_world(solved.initial), m)
        return original(output, solved, *args, **kw)

    dense_scene.run_dense_scene = spy
    warm, failed = set(), []
    for ds, seqs in todo.items():
        for seq in tqdm(seqs, desc=f"dmap {ds}"):
            out = WORK / "dmap_runs" / ds
            n, wh = len(list((links / ds / seq / "images").iterdir())), None
            try:
                shape = (n, Image.open(next((links / ds / seq / "images").iterdir())).size)
                for rep in range(1 if shape in warm else 2):  # kernels and the compiled refiner depend on the shape
                    r = run_scene(fe, solver, p, links / ds, seq, out, scorer=None, dense=True)
                warm.add(shape)
            except Exception:
                traceback.print_exc(); failed.append(f"{ds}/{seq}"); continue
            finally:
                gc.collect(); torch.cuda.empty_cache()
            d = out / seq / "dense"
            cams = json.loads((d / "cameras.json").read_text())
            names, wh = cams["names"], tuple(int(x) for x in cams["image_size"][0])
            assert names == sorted(names)
            fused = np.load(d / "fused.npz")
            w2c = np.concatenate([np.array(cams["R"]), np.array(cams["t"]).reshape(-1, 3, 1)], 2)
            pts, ok, K = to_grid(fused["depth"], w2c, cams["K"], wh)
            support = torch.nn.functional.interpolate(torch.from_numpy(fused["n_support"].astype(np.float32))[:, None],
                                                      size=ok.shape[1:], mode="nearest-exact")[:, 0].numpy()
            t = r["timings"]
            peak = max(t["frontend_peak_bytes"], t["dense_peak_bytes"]) / 2**30
            save_pred("dmap", ds, seq, w2c, K, pts, ok, t["wall_minus_prep_s"], peak, anchor=ok & (support >= 1),
                      match_s=t["match_s"], ba_s=t["ba_s"], dense_s=t["dense_s"])
            names0, depth0, w2c0, m = seen["init"]
            order = [names0.index(x) for x in names]
            by_name = dict(zip(m.names, m.camera_of_view))
            K0 = []
            for x in names:
                c = m.camera_params[by_name[x]]
                fx, fy, cx, cy = c if len(c) == 4 else (c[0], c[0], c[1], c[2])
                K0.append([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            pts, ok, K = to_grid(depth0[order], w2c0[order], K0, wh)
            save_pred("omega", ds, seq, w2c0[order], K, pts, ok, np.nan, np.nan)
            shutil.rmtree(out / seq, ignore_errors=True)  # ours: only this script writes here, all needed arrays are saved
    print("FAILED:" if failed else "all sequences done", *failed, sep="\n  ")


if __name__ == "__main__":
    main()
