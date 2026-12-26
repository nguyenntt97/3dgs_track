"""Stage 1 of GGPT (env ggpt): VGGT-1B point maps, RoMa v2 matching, sparse BA, triangulation.

Same calls and settings as code/ggpt/sfm/run_benchmark_sfm.py (configs/benchmark_sfm.yaml), without DDP, plus
resume, timing and peak memory. Arms written: vggt, ggpt_sfm.
"""
import pycolmap  # noqa: F401  (GGPT: must be imported before spconv/torch)
import argparse
import os
import sys
import time
import traceback

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from common import GGPT, WORK, add_args, dataset_root, pred_path, save_pred, sequences


def main():
    a = add_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    os.chdir(GGPT)
    sys.path[:0] = [str(GGPT), str(GGPT / "vggt")]
    torch.set_float32_matmul_precision("highest")  # required by RoMa v2
    from feedforward import FeedForward_Model
    from matching import init_match_models
    from sfm.dataloader.extracted import ExtractedDataset
    from sfm.run_benchmark_sfm import move_to_device, prepare_batch
    from sfm.sfm_func import run_sfm
    from utils.basic import set_seed

    cfg = OmegaConf.load(GGPT / "configs/benchmark_sfm.yaml")
    # Chunk size of the triangulation only (each track is solved on its own): 50000 and up hit a cuSOLVER bug on this torch.
    cfg.dlt_config.batch_size = 10000
    set_seed(cfg.common_config.seed)
    ff = FeedForward_Model(cfg.feedforward_config).to("cuda").eval()
    matcher = init_match_models(cfg.match_config.models, device="cuda")
    warm, failed = False, []
    for ds in a.datasets:
        data = ExtractedDataset(name=ds, root=str(dataset_root(ds)))
        index = {s: i for i, (s, _) in enumerate(data.sampled_list)}
        for seq in tqdm(sequences(ds, a.limit), desc=f"ggpt sfm {ds}"):
            if pred_path("ggpt_sfm", ds, seq).exists() and not a.overwrite:
                continue
            raw = move_to_device([data[index[seq]]], "cuda")
            gt = prepare_batch(raw, output_width=518)[0]
            try:
                for rep in range(1 if warm else 2):  # the first sequence runs twice: the first pass is warm-up
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        o = ff(gt["images"], preprocessed=True)
                    torch.cuda.synchronize(); t1 = time.perf_counter()
                    ff_peak = torch.cuda.max_memory_allocated() / 2**30
                    ff_K = o["intrinsics"].clone()  # run_sfm shifts the principal point in place
                    s = run_sfm(raw[0]["images"], o, matcher, cfg, gt=gt, output_dir=None)
                    torch.cuda.synchronize(); t2 = time.perf_counter()
                warm = True
            except Exception:
                traceback.print_exc(); failed.append(f"{ds}/{seq}"); continue
            o["intrinsics"] = ff_K
            d = WORK / "ggpt_stage1" / ds / seq
            d.mkdir(parents=True, exist_ok=True)
            torch.save({k: gt[k] for k in ("points", "point_masks", "intrinsics", "extrinsics")}, d / "gt.bin")
            torch.save(o, d / "ff_outputs.bin")
            c = lambda x: x.detach().float().cpu().numpy()
            save_pred("vggt", ds, seq, c(o["extrinsics"]), c(ff_K), c(o["points"]),
                      torch.ones_like(gt["point_masks"]).cpu().numpy(), t1 - t0, ff_peak)
            if not s.get("points_success"):
                failed.append(f"{ds}/{seq} (no triangulated points)"); continue
            torch.save(s, d / "sfm_dlt_outputs.bin")
            save_pred("ggpt_sfm", ds, seq, c(s["extrinsics"]), c(s["intrinsics"]), c(s["points"]),
                      s["point_masks"].cpu().numpy(), t2 - t0, torch.cuda.max_memory_allocated() / 2**30)
    print("FAILED:" if failed else "all sequences done", *failed, sep="\n  ")


if __name__ == "__main__":
    main()
