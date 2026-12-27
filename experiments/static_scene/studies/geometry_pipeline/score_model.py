#!/usr/bin/env python3
"""Score trained rooms for geometry, navigation and image quality.  python score_model.py ROOM NAME=PLY [NAME=PLY ...]   (env radegs, GPU)

Same held-out views, mesh and settings for every candidate. Places where the mesh is wrong are left out (disputed.py). Writes outputs/geometry_pipeline/scores/<room>_<name>.csv, one row per held-out view:
  off5      share of well-seen or steep pixels whose depth is more than 5 cm from the mesh (primary, on low views)
  front     share more than 5 cm in front of it          depth_cm   median depth error
  floor_cm  mean height of floor pixels above the real floor, floor_sd   its spread
  disagree  share of surface seen by two views where the two depths put it more than 5 cm apart
  psnr, ssim, lpips after a colour fit
and <room>_<name>.json with the floor map:
  iou       free floor shared with the mesh map / free floor in either one, counting obstacle cells that touch the free floor (primary)
  phantom   free floor the model blocks                  missing    obstacle cells touching the free floor that the model leaves open
  iou30, missing30   the first version, with obstacle cells up to 30 cm from the free floor. It also counted cells behind walls
  routed    share of 200 start and goal pairs with a route       crossing   share of those routes that pass through a real obstacle
  wall_cm   mean error of the distance to the nearest obstacle
A model made by another renderer can bring its own depth: NAME=PLY@DEPTH_DIR with <view>.npy (z depth, full size) and <view>.png (render).
"""

import csv
import json
import math
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from common import DATA, OUT, RH, load, nvs, photo, views
from splat_map import CELL, Grid, clearance, fill, flatten, routes

room, S = sys.argv[1], 4
R = dict(np.load(DATA / "reference" / f"{room}.npz"))
labels = dict(np.load(RH / "scenes" / room / "labels.npz"))
D = dict(np.load(DATA / "reference" / f"disputed_{room}.npz"))   # places where the mesh itself is wrong, see disputed.py
R["free"] &= ~D["cells"]
test = views(room, "test_low", "test_high")
gts = {}
lp = lpips.LPIPS(net="vgg", verbose=False).cuda().eval()
(OUT / "scores").mkdir(parents=True, exist_ok=True)


def lift(v, z):
    px, py = np.meshgrid(np.arange(2, v["w"], S), np.arange(2, v["h"], S))
    c = np.array(v["c2w"])
    return c[:3, 3] + np.stack([(px + 0.5 - v["w"] / 2) / v["fx"] * z, (py + 0.5 - v["h"] / 2) / v["fy"] * z, z], -1) @ c[:3, :3].T


def floor_scores(b):
    free, near, real = R["free"], R["near"], R["blocked"]
    touch = near & (ndi.distance_transform_edt(~free) * CELL <= 0.075)
    got = routes(clearance(b) > float(R["radius"]), R["pairs"])
    have = [p for p in got if p is not None]
    d, d0 = clearance(b)[free], clearance(real)[free]
    iou = lambda n: (free & ~b).sum() / ((free | n) & (free | ~b)).sum()  # noqa: E731
    return dict(iou=iou(touch), phantom=b[free].mean(), missing=(~b)[touch].mean(), routed=len(have) / len(got),
                crossing=float(np.mean([real[p[:, 0], p[:, 1]].any() for p in have])) if have else 0.0, wall_cm=100 * np.abs(d - d0).mean(),
                iou30=iou(near), missing30=(~b)[near].mean())


def nav(g):
    s, o = g.get_scaling_n_opacity_with_3D_filter
    b = flatten(fill(Grid(R["lo"], R["hi"], R["floor"]), g.get_xyz.detach(), g.get_rotation.detach(), s.detach(), o.detach()))
    return floor_scores(b) | dict(gaussians=len(s)), b


if "--maps" in sys.argv:      # only the floor scores again, from the maps already saved:  python score_model.py ROOM --maps
    for f in sorted((DATA / "reference").glob(f"map_{room}_*.npy")):
        j = OUT / "scores" / f"{room}_{f.stem.split(room + '_', 1)[1]}.json"
        if j.exists():
            j.write_text(json.dumps(json.loads(j.read_text()) | {k: round(float(x), 5) for k, x in floor_scores(np.load(f)).items()}))
    sys.exit()

for a in sys.argv[2:]:
    name, ply = a.split("=", 1)
    ply, _, own = ply.partition("@")
    g = load(ply)
    n, blocked = nav(g)
    Z, rows = {}, []
    for k, v in test.items():
        if own:
            x = torch.tensor(np.array(Image.open(f"{own}/{k}.png")), device="cuda").permute(2, 0, 1).float() / 255
            z = np.load(f"{own}/{k}.npy")
        else:
            with torch.no_grad():
                r = nvs.render(nvs.Cam(v["w"], v["h"], v["fx"], np.array(v["c2w"])), g, nvs.Pipe, nvs.BG, 0.0, require_depth=True)
            x, z = (r["render"].clamp(0, 1) * 255).round() / 255, r["median_depth"].squeeze().cpu().numpy()
        Z[k] = z[2::S, 2::S].astype(float)
        if k not in gts:
            gts[k] = torch.tensor(photo(room, k)).permute(2, 0, 1)
        gt = gts[k].cuda().float() / 255
        with torch.no_grad():
            x = nvs.color_fit(x, gt).clamp(0, 1)
            rows.append(dict(image=k, set=v["role"], spot=v["spot"], psnr=-10 * math.log10(((x - gt) ** 2).mean().item()), ssim=nvs.ssim(x, gt),
                             lpips=lp(x[None] * 2 - 1, gt[None] * 2 - 1).item()))
    for row in rows:
        k = row["image"]
        v, z, t = test[k], np.nan_to_num(Z[k]), R[f"z/{k}"]
        lab = labels[k][: z.shape[0], : z.shape[1]]
        ok = np.isfinite(t) & ((lab == 1) | (lab == 2)) & ~D[k]
        e = z[ok] - t[ok]
        row.update(off5=np.mean(np.abs(e) > 0.05), front=np.mean(e < -0.05), depth_cm=100 * np.median(np.abs(e)))
        p, f = lift(v, z), R[f"floor/{k}"] & ok
        row.update(floor_cm="", floor_sd="", disagree="")
        if f.sum() > 200:
            c = R["floor"]
            h = 100 * (p[f][:, 1] - c[0] * p[f][:, 0] - c[1] * p[f][:, 2] - c[2])
            h = np.clip(h, -30, 30)
            row.update(floor_cm=h.mean(), floor_sd=h.std())
        if f"partner/{k}" in R:
            j, both = str(R[f"partner/{k}"]), R[f"both/{k}"] & ~D[k]
            q, w = test[j], np.linalg.inv(np.array(test[j]["c2w"]))
            y = p[both] @ w[:3, :3].T + w[:3, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                a_, b_ = q["fx"] * y[:, 0] / y[:, 2] + q["w"] / 2, q["fy"] * y[:, 1] / y[:, 2] + q["h"] / 2
            inside = (y[:, 2] > 0.05) & (a_ >= 0) & (b_ >= 0) & (a_ < q["w"] - 4) & (b_ < q["h"] - 4)
            bad = np.ones(len(y), bool)
            bad[inside] = np.abs(Z[j][(b_[inside] // S).astype(int), (a_[inside] // S).astype(int)] - y[inside, 2]) > 0.05
            row["disagree"] = bad.mean()
    with open(OUT / "scores" / f"{room}_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows([{k: round(x, 5) if isinstance(x, float) else x for k, x in r.items()} for r in rows])
    n = {k: round(float(x), 5) for k, x in n.items()}
    (OUT / "scores" / f"{room}_{name}.json").write_text(json.dumps(n))
    np.save(DATA / "reference" / f"map_{room}_{name}.npy", blocked)
    m = lambda s, k: float(np.mean([r[k] for r in rows if r["set"] == s and r[k] != ""]))  # noqa: E731
    print(room, name, " ".join(f"{s[5:]}: off5 {m(s, 'off5'):.2%} front {m(s, 'front'):.2%} depth {m(s, 'depth_cm'):.2f} cm floor {m(s, 'floor_cm'):+.2f}±{m(s, 'floor_sd'):.2f} "
                               f"disagree {m(s, 'disagree'):.2%} psnr {m(s, 'psnr'):.2f} lpips {m(s, 'lpips'):.3f} |" for s in ("test_low", "test_high")), n, flush=True)
