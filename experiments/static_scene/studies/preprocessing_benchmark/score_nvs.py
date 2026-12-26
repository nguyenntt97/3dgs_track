#!/usr/bin/env python3
"""Level C: image quality and depth of a trained RaDe-GS model on the held-out moments.

Every variant is scored against the same pixels. GoPro renders are warped back into the source dataset's image
(each variant refines its own lens), and only the centred crop valid for all variants is used. A per-image,
per-channel gain and offset is fitted for every variant alike, because exposure differs between cameras.

  fixed:   at the pose predicted by the bundle adjustment (primary: sensitive to timing and pose)
  aligned: after optimising only that pose against the image (separates pose error from reconstruction quality)

  python score_nvs.py --model M --ba BA_DIR --lens-from BA_DIR [BA_DIR ...] --streams left right gopro --out scores.csv
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party/RaDe-GS"))
from ba_common import read_dataset, slot_ts, stream_of  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from lpipsPyTorch.modules.lpips import LPIPS  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from utils.graphics_utils import getProjectionMatrix  # noqa: E402

DEV = "cuda"
BG = torch.zeros(3, device=DEV)


class Pipe:
    debug = False
    convert_SHs_python = False
    compute_cov3D_python = False


class Cam:
    def __init__(self, w, h, f, c2w):
        self.image_width, self.image_height = w, h
        self.FoVx, self.FoVy = 2 * math.atan(w / 2 / f), 2 * math.atan(h / 2 / f)
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=DEV)
        self.world_view_transform = w2c.T
        P = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=self.FoVx, fovY=self.FoVy).T.to(DEV)
        self.full_proj_transform = self.world_view_transform @ P
        self.camera_center = torch.tensor(c2w[:3, 3], dtype=torch.float32, device=DEV)


class Moved:
    """The Gaussians seen after a small rigid camera motion xi = (rotation, translation) in the camera frame."""

    def __init__(self, g, c2w):
        self.g = g
        self.c2w = torch.tensor(c2w, dtype=torch.float32, device=DEV)
        with torch.no_grad():
            self.xyz, self.rot, self.feat = g.get_xyz.detach(), g.get_rotation.detach(), g.get_features.detach()
            self.so = tuple(x.detach() for x in g.get_scaling_n_opacity_with_3D_filter)
        self.active_sh_degree = g.active_sh_degree
        self.xi = None

    get_features = property(lambda s: s.feat)
    get_scaling_n_opacity_with_3D_filter = property(lambda s: s.so)

    def _delta(self):
        r, t = self.xi[:3], self.xi[3:]
        th = torch.sqrt((r * r).sum() + 1e-16)
        q = torch.cat([torch.cos(th / 2)[None], torch.sin(th / 2) / th * r])
        Rw, pw = self.c2w[:3, :3], self.c2w[:3, 3]
        qv = Rw @ q[1:]                                    # camera-frame rotation expressed in the world
        return q[0], qv, pw, Rw @ t

    @property
    def get_xyz(self):
        w, v, p, t = self._delta()
        x = self.xyz - p
        c = 2 * torch.linalg.cross(v.expand_as(x), x)
        return x + w * c + torch.linalg.cross(v.expand_as(x), c) + p + t

    @property
    def get_rotation(self):
        w, v, _, _ = self._delta()
        a, b = self.rot[:, :1], self.rot[:, 1:]
        return torch.cat([w * a - (b * v).sum(1, keepdim=True), w * b + a * v + torch.linalg.cross(v.expand_as(b), b)], 1)


def lens_grid(lens, K0, f_new, w, h):
    """For every source pixel, where it falls in this variant's pinhole render (grid_sample coordinates)."""
    f0, cx, cy = K0[0, 0], K0[0, 2], K0[1, 2]
    fs, (k1, k2) = lens["gopro_focal_scale"], lens["gopro_k1k2"]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xd, yd = (u - cx) / (f0 * fs), (v - cy) / (f0 * fs)
    x, y = xd.copy(), yd.copy()
    for _ in range(30):
        r2 = x * x + y * y
        d = 1 + k1 * r2 + k2 * r2 * r2
        x, y = xd / d, yd / d
    return np.stack([(f_new * x + cx + 0.5) / w * 2 - 1, (f_new * y + cy + 0.5) / h * 2 - 1], -1)


def inner_crop(valids):
    v = np.logical_and.reduce(valids)
    h, w = v.shape
    for m in range(0, h // 4):
        mx = round(m * w / h)
        if v[m:h - m, mx:w - mx].all():
            return m, h - m, mx, w - mx
    raise RuntimeError("no valid crop")


def color_fit(x, gt):
    """Per-channel gain and offset (least squares) mapping render x onto gt; no gradient through the fit."""
    with torch.no_grad():
        mx, mg = x.mean((1, 2), keepdim=True), gt.mean((1, 2), keepdim=True)
        a = ((x - mx) * (gt - mg)).mean((1, 2), keepdim=True) / ((x - mx) ** 2).mean((1, 2), keepdim=True).clamp(min=1e-6)
    return a * (x - mx) + mg


def ssim(x, y):
    k = torch.exp(-(torch.arange(11, device=DEV, dtype=torch.float32) - 5) ** 2 / (2 * 1.5 ** 2))
    k = (k / k.sum())[None]
    win = (k.T @ k)[None, None].expand(3, 1, 11, 11)
    f = lambda z: F.conv2d(z[None], win, groups=3)[0]  # noqa: E731
    mx, my = f(x), f(y)
    sx, sy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    return (((2 * mx * my + 1e-4) * (2 * sxy + 9e-4)) / ((mx ** 2 + my ** 2 + 1e-4) * (sx + sy + 9e-4))).mean().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ba", type=Path, required=True)
    ap.add_argument("--lens-from", type=Path, nargs="+", required=True, help="all variants whose lens defines the common crop")
    ap.add_argument("--source", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_radegs")
    ap.add_argument("--split", type=Path, default=ROOT / "experiments/static_scene/studies/preprocessing_benchmark/split_oic_5f_ais_seq1.json")
    ap.add_argument("--depth", type=Path, default=ROOT / "data/preprocessing_benchmark/prep/depth_eval.npz")
    ap.add_argument("--traj", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_ba/quest_traj.npz")
    ap.add_argument("--streams", nargs="+", default=["left", "right", "gopro"])
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--align-n", type=int, default=48, help="interleaved views per stream that also get a pose fit")
    ap.add_argument("--align-iters", type=int, default=100)
    ap.add_argument("--self-test", action="store_true", help="perturb poses by 0.3 deg / 10 mm: the fit must undo it")
    ap.add_argument("--save", type=Path, default=None, help="save a few render / photo pairs here")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    g = GaussianModel(3)
    g.load_ply(str(a.model / f"point_cloud/iteration_{a.iteration}/point_cloud.ply"))
    split = json.loads(a.split.read_text())["images"]
    cams, images = read_dataset(a.ba / "dataset")
    scams, _ = read_dataset(a.source)
    lp = LPIPS("vgg", "0.1").to(DEV).eval()

    # GoPro lens warp and the crop shared by all variants
    gid = max(scams)  # GoPro camera id in the source dataset
    sg = scams[gid]
    grid, valids = None, []
    for d in a.lens_from:
        L = json.loads((d / "ba_result.json").read_text())
        f = read_dataset(d / "dataset")[0][gid]["K"][0, 0]
        gr = lens_grid(L, sg["K"], f, sg["w"], sg["h"])
        lim = 1 - 2 / np.array([sg["w"], sg["h"]])
        valids.append((np.abs(gr) <= lim).all(-1))
        if d.resolve() == a.ba.resolve():
            grid = torch.tensor(gr, dtype=torch.float32, device=DEV)[None]
    crop = {"gopro": inner_crop(valids)}
    if grid is None and "gopro" in a.streams:  # a variant outside --lens-from: same crop, own lens
        gr = lens_grid(json.loads((a.ba / "ba_result.json").read_text()), sg["K"], cams[gid]["K"][0, 0], sg["w"], sg["h"])
        t, b, l, r = crop["gopro"]
        assert np.abs(gr[t:b, l:r]).max() <= 1, "the common crop is not covered by this variant's render"
        grid = torch.tensor(gr, dtype=torch.float32, device=DEV)[None]

    def shoot(pc, cam, s):
        im = render(cam, pc, Pipe, BG, 0.0, require_depth=False)["render"]
        if s == "gopro":
            im = F.grid_sample(im[None], grid, mode="bicubic", align_corners=False)[0]
            t, b, l, r = crop["gopro"]
            im = im[:, t:b, l:r]
        return im

    def score(im, gt):
        x = color_fit(im, gt).clamp(0, 1)
        mse = ((x - gt) ** 2).mean().item()
        return dict(psnr=-10 * math.log10(mse), ssim=ssim(x, gt), lpips=lp(x[None] * 2 - 1, gt[None] * 2 - 1).item())

    todo = {s: sorted((im for im in images if im["name"] in split and stream_of(im["name"]) == s), key=lambda i: slot_ts(i["name"]))
            for s in a.streams}
    rng = np.random.default_rng(0)
    rows = []
    for s, ims in todo.items():
        inter = [im["name"] for im in ims if split[im["name"]] == "interleaved"]
        fit = {inter[i] for i in np.linspace(0, len(inter) - 1, min(a.align_n, len(inter))).round().astype(int)}
        if a.self_test:
            ims = [im for im in ims if im["name"] in fit]
        for n, im in enumerate(ims):
            c = cams[im["cam"]]
            gt = cv2.cvtColor(cv2.imread(str(a.source / "images" / im["name"])), cv2.COLOR_BGR2RGB)
            gt = torch.tensor(gt, device=DEV).permute(2, 0, 1).float() / 255
            if s == "gopro":
                t, b, l, r = crop["gopro"]
                gt = gt[:, t:b, l:r]
            c2w = im["c2w"].copy()
            if a.self_test:
                ax = rng.standard_normal(6)
                D = np.eye(4)
                D[:3, :3] = cv2.Rodrigues(np.radians(0.3) * ax[:3] / np.linalg.norm(ax[:3]))[0]
                D[:3, 3] = 0.01 * ax[3:] / np.linalg.norm(ax[3:])
            row = dict(image=im["name"], stream=s, split=split[im["name"]])
            cam = Cam(c["w"], c["h"], c["K"][0, 0], c2w)
            with torch.no_grad():
                out = shoot(g, cam, s)
                row.update({f"fixed_{k}": v for k, v in score(out, gt).items()})
            if im["name"] in fit:
                def align(c2w0):
                    pc = Moved(g, c2w0)
                    cam0 = Cam(c["w"], c["h"], c["K"][0, 0], c2w0)
                    r_ = torch.zeros(3, device=DEV, requires_grad=True)
                    t_ = torch.zeros(3, device=DEV, requires_grad=True)
                    opt = torch.optim.Adam([dict(params=[r_], lr=4e-4), dict(params=[t_], lr=1.5e-3)])
                    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.align_iters, eta_min=2e-5)
                    for it in range(a.align_iters):
                        pc.xi = torch.cat([r_, t_])
                        # coarse to fine: 8x, 4x, 2x smaller images first, so a shift of several pixels can be undone
                        k = next((k for k, e in ((8, 0.25), (4, 0.45), (2, 0.65)) if it < e * a.align_iters), 1)
                        x, y = shoot(pc, cam0, s), gt
                        if k > 1:
                            x, y = F.avg_pool2d(x[None], k)[0], F.avg_pool2d(y[None], k)[0]
                        (color_fit(x, y) - y).abs().mean().backward()
                        opt.step()
                        opt.zero_grad()
                        sch.step()
                    with torch.no_grad():
                        pc.xi = torch.cat([r_, t_])
                        x = r_.detach().cpu().numpy(), t_.detach().cpu().numpy()
                        return score(shoot(pc, cam0, s), gt), x

                sc, (r_, t_) = align(c2w)
                row.update({f"aligned_{k}": v for k, v in sc.items()})
                row.update(shift_deg=float(np.degrees(np.linalg.norm(r_))), shift_mm=float(1000 * np.linalg.norm(t_)))
                if a.self_test:
                    # the fit moves the scene by M (camera frame): starting from c2w @ D it should land where c2w did
                    sc2, (r2, t2) = align(c2w @ D)
                    M = lambda r, t: np.vstack([np.c_[cv2.Rodrigues(r.astype(np.float64))[0], t], [0, 0, 0, 1]])  # noqa: E731
                    A1, A2 = np.linalg.inv(M(r_, t_)), D @ np.linalg.inv(M(r2, t2))
                    E = np.linalg.inv(A1) @ A2
                    row.update(psnr_from_perturbed=sc2["psnr"], left_deg=float(np.degrees(np.linalg.norm(cv2.Rodrigues(E[:3, :3])[0]))),
                               left_mm=float(1000 * np.linalg.norm(E[:3, 3])))
            rows.append(row)
            if a.save and split[im["name"]] == "interleaved" and im["name"] in fit and len(fit) and sorted(fit).index(im["name"]) % 12 == 5:
                a.save.mkdir(parents=True, exist_ok=True)
                pair = torch.cat([color_fit(out, gt).clamp(0, 1), gt], 2)
                cv2.imwrite(str(a.save / im["name"].replace(".png", ".jpg")),
                            (pair.permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).astype(np.uint8))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)

    def table(group, keys, stat):
        for k in sorted({tuple(r[g_] for g_ in group) for r in rows}):
            sel = [r for r in rows if tuple(r[g_] for g_ in group) == k]
            print(*k, len(sel), {m: round(float(stat([r[m] for r in sel if m in r])), 3) for m in keys if any(m in r for r in sel)})

    if a.self_test:
        table(["stream"], ["fixed_psnr", "aligned_psnr", "psnr_from_perturbed", "left_deg", "left_mm"], np.median)
        return

    # depth: raw Quest depth maps at their recorded pose, moved by the variant's slow tracking correction
    z = np.load(a.depth)
    t0, t1 = np.load(a.traj), np.load(a.ba / "traj_refined.npz")
    err, serr, bias = [], [], []
    for d, t, K, c2w in zip(z["depth"], z["t_ms"], z["K"], z["c2w"]):
        i, j = np.abs(t0["t_ms"] - t).argmin(), np.abs(t1["t_ms"] - t).argmin()
        if abs(t0["t_ms"][i] - t1["t_ms"][j]) > 1:
            continue
        pose = t1["c2w_left"][j] @ np.linalg.inv(t0["c2w_left"][i]) @ c2w
        h, w = d.shape
        half = max(K[0, 2] + 0.5, w - K[0, 2], K[1, 2] + 0.5, h - K[1, 2]) + 1
        n = 2 * math.ceil(half)
        with torch.no_grad():
            r = render(Cam(n, n, K[0, 0], pose), g, Pipe, BG, 0.0, require_depth=True)
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            gx = (u - K[0, 2]) / (n / 2)
            gy = (v - K[1, 2]) * K[0, 0] / K[1, 1] / (n / 2)
            gr = torch.tensor(np.stack([gx, gy], -1), dtype=torch.float32, device=DEV)[None]
            pred = F.grid_sample(r["median_depth"].reshape(1, 1, n, n), gr, align_corners=False)[0, 0].cpu().numpy()
            al = F.grid_sample(r["mask"].reshape(1, 1, n, n), gr, align_corners=False)[0, 0].cpu().numpy()
        gyx = np.hypot(*np.gradient(d)) / np.maximum(d, 1e-3)
        ok = (d > 0.3) & (d < 5) & (gyx < 0.05) & (al > 0.9) & (pred > 0.05)
        if ok.sum() < 5000:
            continue
        ratio = pred[ok] / d[ok]
        err.append(np.median(np.abs(ratio - 1)))
        serr.append(np.median(np.abs(ratio / np.median(ratio) - 1)))
        bias.append(np.median(ratio) - 1)
    summ = dict(depth_maps=len(err), depth_absrel=float(np.mean(err)), depth_absrel_scaled=float(np.mean(serr)),
                depth_bias=float(np.median(bias)), n_gaussians=int(g.get_xyz.shape[0]), gopro_crop=crop["gopro"])
    a.out.with_suffix(".json").write_text(json.dumps(summ, indent=1))
    table(["stream", "split"], ["fixed_psnr", "fixed_ssim", "fixed_lpips", "aligned_psnr", "shift_deg", "shift_mm"], np.mean)
    print(summ)


if __name__ == "__main__":
    main()
