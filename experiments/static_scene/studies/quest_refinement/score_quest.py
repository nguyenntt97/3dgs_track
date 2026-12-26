#!/usr/bin/env python3
"""Image quality of one Quest model on the held-out images, measured in two ways.

  own     at the pose the variant predicts for the held-out image
  scene   after fitting only the pose to the photo: removes pose error, so it compares the scenes (primary)
Both use the camera model the variant was trained with (rolling-shutter warp only with --rs). A model trained without
the warp has partly baked the distortion into its scene, so scoring it with the warp would be unfair to it.
  own_rs  predicted pose with the warp on, for every variant (diagnostic only)

A gain and offset per color channel is fitted per image; a 12 px border is left out for every variant.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT / "experiments/static_scene/studies/preprocessing_benchmark")]
from score_nvs import BG, DEV, LPIPS, Cam, GaussianModel, Moved, Pipe, color_fit, read_dataset, render, slot_ts, ssim, stream_of  # noqa: E402
from rolling_shutter import Warp  # noqa: E402

M = 12


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ba", type=Path, required=True)
    ap.add_argument("--poses", type=Path, default=None)
    ap.add_argument("--rs-grid", type=Path, required=True)
    ap.add_argument("--rs", action="store_true", help="the variant itself models the rolling shutter")
    ap.add_argument("--source", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_radegs")
    ap.add_argument("--split", type=Path, default=ROOT / "experiments/static_scene/studies/preprocessing_benchmark/split_oic_5f_ais_seq1.json")
    ap.add_argument("--fit-every", type=int, default=3, help="every n-th held-out image per camera also gets the pose fit")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    g = GaussianModel(3)
    g.load_ply(str(a.model / "point_cloud/iteration_30000/point_cloud.ply"))
    split = json.loads(a.split.read_text())["images"]
    cams, images = read_dataset(a.ba / "dataset")
    new = {}
    if a.poses:
        z = np.load(a.poses)
        new = dict(zip(z["names"].astype(str), z["c2w"]))
    warp = Warp(a.rs_grid)
    lp = LPIPS("vgg", "0.1").to(DEV).eval()

    def shoot(pc, cam, name, rs):
        im = render(cam, pc, Pipe, BG, 0.0, require_depth=False)["render"]
        return warp(im, name) if rs else im

    def score(im, gt):
        x, y = color_fit(im[:, M:-M, M:-M], gt[:, M:-M, M:-M]).clamp(0, 1), gt[:, M:-M, M:-M]
        return dict(psnr=float(-10 * torch.log10(((x - y) ** 2).mean())), ssim=ssim(x, y), lpips=lp(x[None] * 2 - 1, y[None] * 2 - 1).item())

    rows = []
    for s in ("left", "right"):
        ims = sorted((im for im in images if im["name"] in split and stream_of(im["name"]) == s), key=lambda i: slot_ts(i["name"]))
        for n, im in enumerate(ims[:a.limit]):
            name, c = im["name"], cams[im["cam"]]
            c2w = new.get(name, im["c2w"])
            gt = cv2.cvtColor(cv2.imread(str(a.source / "images" / name)), cv2.COLOR_BGR2RGB)
            gt = torch.tensor(gt, device=DEV).permute(2, 0, 1).float() / 255
            cam = Cam(c["w"], c["h"], c["K"][0, 0], c2w)
            row = dict(image=name, stream=s, split=split[name])
            with torch.no_grad():
                im0 = render(cam, g, Pipe, BG, 0.0, require_depth=False)["render"]
                w = score(warp(im0, name), gt)
                row.update({f"own_{k}": v for k, v in (w if a.rs else score(im0, gt)).items()})
                row.update({f"own_rs_{k}": v for k, v in w.items()})
            if n % a.fit_every == 0:
                pc = Moved(g, c2w)
                r_, t_ = (torch.zeros(3, device=DEV, requires_grad=True) for _ in range(2))
                opt = torch.optim.Adam([dict(params=[r_], lr=4e-4), dict(params=[t_], lr=1.5e-3)])
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=2e-5)
                for it in range(a.iters):
                    pc.xi = torch.cat([r_, t_])
                    x, y = shoot(pc, cam, name, a.rs)[:, M:-M, M:-M], gt[:, M:-M, M:-M]
                    k = next((k for k, e in ((4, 0.3), (2, 0.55)) if it < e * a.iters), 1)
                    if k > 1:
                        x, y = F.avg_pool2d(x[None], k)[0], F.avg_pool2d(y[None], k)[0]
                    (color_fit(x, y) - y).abs().mean().backward()
                    opt.step()
                    opt.zero_grad()
                    sch.step()
                with torch.no_grad():
                    pc.xi = torch.cat([r_, t_])
                    x = shoot(pc, cam, name, a.rs)
                    row.update({f"scene_{k}": v for k, v in score(x, gt).items()})
                    row.update(shift_deg=float(np.degrees(r_.norm().item())), shift_mm=1000 * t_.norm().item())
                    if a.save and n % (a.fit_every * 5) == 0:
                        a.save.mkdir(parents=True, exist_ok=True)
                        p = torch.cat([color_fit(x, gt).clamp(0, 1), gt], 2)
                        cv2.imwrite(str(a.save / name), (p.permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).round().astype(np.uint8))
            rows.append(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    for sp in ("interleaved", "block"):
        r = [x for x in rows if x["split"] == sp]
        if r:
            print(a.model.name, sp, {k: round(float(np.mean([x[k] for x in r if k in x])), 3) for k in
                  ("own_psnr", "own_rs_psnr", "scene_psnr", "own_ssim", "scene_ssim", "scene_lpips", "shift_deg", "shift_mm") if any(k in x for x in r)})
    a.out.with_suffix(".json").write_text(json.dumps(dict(n_gaussians=int(g.get_xyz.shape[0]))))


if __name__ == "__main__":
    main()
