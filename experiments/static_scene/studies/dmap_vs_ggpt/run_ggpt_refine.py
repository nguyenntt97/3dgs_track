"""Stage 2 of GGPT (env ggpt): the point transformer that corrects VGGT's points towards the anchor geometry.

  --geometry sfm    GGPT's own triangulated points     -> arm ggpt       (the published method)
  --geometry dmap   DMap's fused depths as the anchor  -> arm dmap_ggpt  (hybrid; same VGGT points and network)
Chunking, network and aggregation are those of code/ggpt/ggpt/run_benchmark_ggpt.py.
"""
import pycolmap  # noqa: F401
import argparse
import os
import sys
import time

if os.environ.get("PYTHONHASHSEED") != "0":  # GGPT seeds its chunk sampling with hash(scene name)
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from common import GGPT, WORK, add_args, pred_path, save_pred, sequences


def main():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--geometry", choices=["sfm", "dmap"], default="sfm")
    a = ap.parse_args()
    arm, source = ("ggpt", "ggpt_sfm") if a.geometry == "sfm" else ("dmap_ggpt", "dmap")
    os.chdir(GGPT)
    sys.path[:0] = [str(GGPT)]
    from hydra.utils import instantiate
    from ggpt.dataloader import base_dataset
    from ggpt.dataloader.eval_dataset import EvalDataset
    from utils.common import move_to_device, set_seed
    from utils.points import aggregate_chunks

    cfg = OmegaConf.load(GGPT / "configs/benchmark_ggpt.yaml")
    set_seed(cfg.common_config.seed)
    model = instantiate(cfg.ggptmodel_config).eval()
    raw = torch.load(cfg.common_config.load_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict({k.replace("module.", ""): v for k, v in raw.get("model", raw).items()}, strict=True)
    model = model.to("cuda")

    # The loader also reads files and aligns the ground truth for evaluation. Neither belongs in GGPT's run time.
    spent = {"load": 0.0, "align": []}
    align, load_scene = base_dataset.umeyama_alignment, EvalDataset.load_scene

    def timed_align(*args, **kw):
        t = time.perf_counter(); r = align(*args, **kw); spent["align"].append(time.perf_counter() - t); return r

    def timed_load(self, idx):
        t = time.perf_counter(); r = load_scene(self, idx); spent["load"] += time.perf_counter() - t; return r

    base_dataset.umeyama_alignment, EvalDataset.load_scene = timed_align, timed_load
    notes, warm = [], False
    for ds in a.datasets:
        for seq in tqdm(sequences(ds, a.limit), desc=f"{arm} {ds}"):
            src = pred_path(source, ds, seq)
            if pred_path(arm, ds, seq).exists() and not a.overwrite:
                continue
            folder = WORK / "ggpt_stage1" / ds / seq
            if not src.exists() or not (folder / "ff_outputs.bin").exists():
                notes.append(f"{ds}/{seq}: no {source} result, skipped"); continue
            geo = np.load(src)
            if a.geometry == "dmap":  # same folder layout, DMap points in place of the triangulated ones
                hybrid = WORK / "hybrid_stage1" / ds / seq
                hybrid.mkdir(parents=True, exist_ok=True)
                for f in ("ff_outputs.bin", "gt.bin"):
                    (hybrid / f).unlink(missing_ok=True); (hybrid / f).symlink_to(folder / f)
                m = geo["mask"] & geo["anchor"] if "anchor" in geo else geo["mask"]
                torch.save({"points": torch.from_numpy(np.where(m[..., None], geo["pts"], 0)),
                            "point_masks": torch.from_numpy(m)}, hybrid / "sfm_dlt_outputs.bin")
                folder = hybrid
            data = EvalDataset(data_dict={ds: str(folder)}, pca_transform=False, chunk_sample="random")
            for rep in range(1 if warm else 2):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                spent.update(load=0.0, align=[])
                t0 = time.perf_counter()
                try:
                    chunks, scene = data[0]
                except RuntimeError as e:  # fewer than 10 anchor points on the ground truth
                    notes.append(f"{ds}/{seq}: {e}"); break
                pts, conf = [], []
                for ch in chunks:
                    ch = move_to_device([ch], "cuda")
                    with torch.no_grad():
                        o = model(ch)
                    pts.append(data.unnormalize_pts(ch[0], o["ff_pts_out"])); conf.append(o["ff_pts_conf_out"])
                if chunks:
                    masks = torch.stack([c["msks_in_scene"] for c in chunks]).to("cuda")
                    out = aggregate_chunks(torch.cat(pts), torch.cat(conf), masks, scene)[0]
                else:
                    notes.append(f"{ds}/{seq}: no valid chunk, VGGT points kept"); out = scene["ff_pts"]
                torch.cuda.synchronize(); dt = time.perf_counter() - t0 - spent["load"] - sum(spent["align"][1:])
            else:
                warm = True
                assert scene["scene_name"] == seq
                out = out.float().cpu().numpy()
                save_pred(arm, ds, seq, geo["w2c"], geo["K"], out, np.isfinite(out).all(-1), float(geo["time_s"]) + dt,
                          max(float(geo["peak_gib"]), torch.cuda.max_memory_allocated() / 2**30))
    print("NOTES:" if notes else "all sequences done", *notes, sep="\n  ")


if __name__ == "__main__":
    main()
