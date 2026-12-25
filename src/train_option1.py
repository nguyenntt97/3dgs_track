#!/usr/bin/env python3
"""Full training script for Option 1 v2 (ResNet34-FPN + 1x Subdivision + 2-Stage PBR HumanGS + EnvLight)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "third_party" / "RaDe-GS") not in sys.path:
    sys.path.insert(0, str(ROOT / "third_party" / "RaDe-GS"))

from lpipsPyTorch.modules.lpips import LPIPS

from option1.mvhumannet_dataset import MVHumanNetPairDataset, MVHumanNetSequenceDataset
from option1.pbr_relight import pbr_regularization_loss
from option1.pipeline import Option1Human4DGSPipeline
from option1.rade_renderer import render_gaussians


def ssim_loss(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    _, h, w = img1.shape
    ws = min(window_size, h, w)
    if ws % 2 == 0:
        ws = max(1, ws - 1)
    if ws < 3:
        return torch.tensor(0.0, device=img1.device, dtype=img1.dtype)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = ws // 2
    x = img1.unsqueeze(0)
    y = img2.unsqueeze(0)
    mu_x = F.avg_pool2d(x, ws, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, ws, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(x * x, ws, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, ws, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, ws, stride=1, padding=pad) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return 1.0 - ssim_map.mean()


def fg_bbox(mask: torch.Tensor, pad: int = 16) -> Tuple[int, int, int, int]:
    """Return padded (y0, y1, x0, x1) for a (1, H, W) mask tensor."""
    _, H, W = mask.shape
    ys, xs = torch.where(mask[0] > 0.5)
    if ys.numel() == 0:
        return 0, H, 0, W
    y0 = max(0, int(ys.min().item()) - pad)
    y1 = min(H, int(ys.max().item()) + 1 + pad)
    x0 = max(0, int(xs.min().item()) - pad)
    x1 = min(W, int(xs.max().item()) + 1 + pad)
    return y0, y1, x0, x1


def compute_metrics(
    pred: torch.Tensor,
    alpha: torch.Tensor,
    gt_rgb: torch.Tensor,
    gt_mask: torch.Tensor,
    lpips_fn: LPIPS | None = None,
) -> Dict[str, float]:
    pred_c = pred.clamp(0.0, 1.0)
    full_mse = F.mse_loss(pred_c, gt_rgb).item()
    full_psnr = float(-10.0 * math.log10(max(full_mse, 1e-8)))

    y0, y1, x0, x1 = fg_bbox(gt_mask, pad=16)
    pred_crop = pred_c[:, y0:y1, x0:x1]
    gt_crop = gt_rgb[:, y0:y1, x0:x1]
    bbox_mse = F.mse_loss(pred_crop, gt_crop).item()
    bbox_psnr = float(-10.0 * math.log10(max(bbox_mse, 1e-8)))
    bbox_ssim = float(1.0 - ssim_loss(pred_crop, gt_crop).item())

    bbox_lpips = 0.0
    if lpips_fn is not None and pred_crop.shape[1] >= 32 and pred_crop.shape[2] >= 32:
        bbox_lpips = float(
            lpips_fn(2.0 * pred_crop.unsqueeze(0) - 1.0, 2.0 * gt_crop.unsqueeze(0) - 1.0).mean().item()
        )

    fg = gt_mask > 0.5
    fg_sum = float(fg.sum().item())
    if fg_sum > 0:
        fg_mse = float(((pred_c - gt_rgb).pow(2) * fg).sum().item() / (3.0 * fg_sum))
        fg_psnr = float(-10.0 * math.log10(max(fg_mse, 1e-8)))
    else:
        fg_psnr = full_psnr

    inter = ((alpha > 0.5) & fg).sum().float()
    union = ((alpha > 0.5) | fg).sum().clamp(min=1).float()
    iou = float((inter / union).item())

    return {
        "full_psnr": full_psnr,
        "bbox_psnr": bbox_psnr,
        "fg_psnr": fg_psnr,
        "bbox_ssim": bbox_ssim,
        "bbox_lpips": bbox_lpips,
        "mask_iou": iou,
    }


@torch.no_grad()
def evaluate_subject(
    model: Option1Human4DGSPipeline,
    val_ds: MVHumanNetSequenceDataset,
    device: torch.device,
    lpips_fn: LPIPS | None = None,
    use_residual: bool = True,
) -> Dict[str, float]:
    model.eval()
    f0 = val_ds[0]
    n_in = int(f0["num_input_views"])
    img0 = f0["images"][:n_in].to(device)
    msk0 = f0["masks"][:n_in].to(device)
    K_in = f0["K"][:n_in].to(device)
    w2c_in = f0["w2c"][:n_in].to(device)
    K_ev = f0["K"][n_in:].to(device)
    w2c_ev = f0["w2c"][n_in:].to(device)
    v0 = f0["vertices"].to(device)
    faces = f0["faces"].to(device)

    canon = model.init_canonical(img0 * msk0, K_in, w2c_in, v0, faces, masks0=msk0)

    agg = {
        "full_psnr": [], "bbox_psnr": [], "fg_psnr": [],
        "bbox_ssim": [], "bbox_lpips": [], "mask_iou": [],
    }
    for t in range(len(val_ds)):
        ft = val_ds[t]
        img_in = ft["images"][:n_in].to(device)
        msk_in = ft["masks"][:n_in].to(device)
        img_ev = ft["images"][n_in:].to(device)
        msk_ev = ft["masks"][n_in:].to(device)
        vt = ft["vertices"].to(device)

        gs = model.forward_live(
            canon=canon,
            target_vertices=vt,
            faces=faces,
            live_images=img_in * msk_in,
            K=K_in,
            w2c=w2c_in,
            live_masks=msk_in,
            use_residual=use_residual,
        )
        env_cache = model.prepare_env(global_feat=gs.get("live_global_feat"))
        V_ev, _, H, W = img_ev.shape
        for v in range(V_ev):
            cols, _, _ = model.shade_for_view(gs, w2c_ev[v], env_cache=env_cache)
            out = render_gaussians(
                means3D=gs["means3D"],
                scales=gs["scales"],
                rotations=gs["rotations"],
                opacities=gs["opacities"],
                shs=None,
                K=K_ev[v],
                w2c=w2c_ev[v],
                width=W,
                height=H,
                colors_precomp=cols,
            )
            m = compute_metrics(out["render"], out["alpha"], img_ev[v] * msk_ev[v], msk_ev[v], lpips_fn=lpips_fn)
            for k, val in m.items():
                agg[k].append(val)

    return {k: float(np.mean(v)) for k, v in agg.items()}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", nargs="+", default=["100001", "100002", "100003", "100004", "100005"])
    ap.add_argument("--val-subject", type=str, default="100006")
    ap.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data/mvhumannet/48cam/MVHumanNet_Part_01/extracted",
    )
    ap.add_argument("--num-views", type=int, default=8)
    ap.add_argument("--num-eval-views", type=int, default=4)
    ap.add_argument("--num-target-views", type=int, default=3)
    ap.add_argument("--image-scale", type=float, default=0.5)
    ap.add_argument("--frame-stride", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=60)
    ap.add_argument("--val-max-frames", type=int, default=15)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr", type=float, default=1e-4)
    ap.add_argument("--num-offset-gaussians", type=int, default=1)
    ap.add_argument("--no-subdivide", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/option1_pbr_v2")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subject_dirs = [args.data_root / sid for sid in args.subjects]
    for sdir in subject_dirs:
        if not sdir.exists():
            raise FileNotFoundError(f"Subject directory not found: {sdir}")
    val_dir = args.data_root / args.val_subject
    if not val_dir.exists():
        raise FileNotFoundError(f"Val subject directory not found: {val_dir}")

    train_ds = MVHumanNetPairDataset(
        subject_dirs=subject_dirs,
        num_input_views=args.num_views,
        num_eval_views=args.num_eval_views,
        num_target_views=args.num_target_views,
        image_scale=args.image_scale,
        frame_stride=args.frame_stride,
        max_frames_per_subject=args.max_frames,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_ds = MVHumanNetSequenceDataset(
        val_dir,
        num_views=args.num_views,
        num_eval_views=args.num_eval_views,
        image_scale=args.image_scale,
        frame_stride=max(1, args.frame_stride * 2),
        max_frames=args.val_max_frames,
    )
    assert set(val_ds.input_view_names).isdisjoint(set(val_ds.eval_view_names))

    subdivide = not args.no_subdivide
    model = Option1Human4DGSPipeline(
        feat_dim=64,
        hidden_dim=128,
        num_offset_gaussians=args.num_offset_gaussians,
        subdivide=subdivide,
    ).to(device)

    lpips_fn = LPIPS("alex", "0.1").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW([
        {"params": list(model.backbone_params()), "lr": args.backbone_lr, "weight_decay": 1e-4},
        {"params": list(model.head_params()), "lr": args.lr, "weight_decay": 1e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Training Option 1 v2 (PBR): subjects={args.subjects} ({len(train_ds)} frames/epoch), "
        f"val={args.val_subject} ({len(val_ds)} frames, {len(val_ds.eval_view_names)} disjoint novel views), "
        f"scale={args.image_scale}, subdivide={subdivide}, offsets={args.num_offset_gaussians}, epochs={args.epochs}",
        flush=True,
    )

    best_bbox_psnr = -1e9
    history = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        total_loss = 0.0
        steps = 0

        for batch in train_loader:
            img0 = batch["canon_images"][0].to(device, non_blocking=True)
            msk0 = batch["canon_masks"][0].to(device, non_blocking=True)
            K0 = batch["canon_K"][0].to(device, non_blocking=True)
            w2c0 = batch["canon_w2c"][0].to(device, non_blocking=True)
            v0 = batch["canon_vertices"][0].to(device, non_blocking=True)
            faces = batch["canon_faces"][0].to(device, non_blocking=True)

            imgt = batch["live_images"][0].to(device, non_blocking=True)
            mskt = batch["live_masks"][0].to(device, non_blocking=True)
            Kt = batch["live_K"][0].to(device, non_blocking=True)
            w2ct = batch["live_w2c"][0].to(device, non_blocking=True)
            vt = batch["live_vertices"][0].to(device, non_blocking=True)

            tgt_imgs = batch["target_images"][0].to(device, non_blocking=True)
            tgt_msks = batch["target_masks"][0].to(device, non_blocking=True)
            tgt_Ks = batch["target_K"][0].to(device, non_blocking=True)
            tgt_w2cs = batch["target_w2c"][0].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            canon = model.init_canonical(img0 * msk0, K0, w2c0, v0, faces, masks0=msk0)
            gs = model.forward_live(
                canon=canon,
                target_vertices=vt,
                faces=faces,
                live_images=imgt * mskt,
                K=Kt,
                w2c=w2ct,
                live_masks=mskt,
                use_residual=True,
            )
            env_cache = model.prepare_env(global_feat=gs.get("live_global_feat"))
            env_map, sh_irrad, _ = env_cache

            V_tgt, _, H, W = tgt_imgs.shape
            loss = torch.tensor(0.0, device=device)
            for rv in range(V_tgt):
                cols, _, _ = model.shade_for_view(gs, tgt_w2cs[rv], env_cache=env_cache)
                gt_msk = tgt_msks[rv]
                # Random background compositing eliminates the black-bg transparency cheat
                u_bg = float(torch.rand(1).item())
                if u_bg < 0.2:
                    bg_color = torch.zeros(3, device=device, dtype=torch.float32)
                elif u_bg < 0.4:
                    bg_color = torch.ones(3, device=device, dtype=torch.float32)
                else:
                    bg_color = torch.rand(3, device=device, dtype=torch.float32)
                gt_rgb = tgt_imgs[rv] * gt_msk + bg_color.view(3, 1, 1) * (1.0 - gt_msk)
                out = render_gaussians(
                    means3D=gs["means3D"],
                    scales=gs["scales"],
                    rotations=gs["rotations"],
                    opacities=gs["opacities"],
                    shs=None,
                    K=tgt_Ks[rv],
                    w2c=tgt_w2cs[rv],
                    width=W,
                    height=H,
                    bg_color=bg_color,
                    colors_precomp=cols,
                )
                y0, y1, x0, x1 = fg_bbox(gt_msk, pad=16)
                pred_crop = out["render"][:, y0:y1, x0:x1]
                gt_crop = gt_rgb[:, y0:y1, x0:x1]
                alpha_crop = out["alpha"][:, y0:y1, x0:x1]
                msk_crop = gt_msk[:, y0:y1, x0:x1]
                l_bbox = (
                    0.8 * F.l1_loss(pred_crop, gt_crop)
                    + 0.2 * ssim_loss(pred_crop, gt_crop)
                    + 0.5 * F.l1_loss(alpha_crop, msk_crop)
                )
                if pred_crop.shape[1] >= 32 and pred_crop.shape[2] >= 32:
                    l_lpips = lpips_fn(
                        2.0 * pred_crop.clamp(0.0, 1.0).unsqueeze(0) - 1.0,
                        2.0 * gt_crop.unsqueeze(0) - 1.0,
                    ).mean()
                    l_bbox = l_bbox + 0.15 * l_lpips
                l_full = 0.25 * F.l1_loss(out["render"], gt_rgb) + 0.25 * F.l1_loss(out["alpha"], gt_msk)
                loss = loss + l_bbox + l_full

            loss = loss / V_tgt
            pbr_reg = pbr_regularization_loss(env_map, sh_irrad, gs["normal_local"], gs["metallic"], gs["ao"])
            loss = (
                loss
                + 0.02 * gs["d_xyz"].pow(2).mean()
                + 0.05 * F.relu(gs["scales"] - 0.015).pow(2).mean()
                + 0.02 * gs["surf_offsets"].pow(2).mean()
                + 0.05 * pbr_reg["norm_reg"]
                + 0.005 * pbr_reg["env_tv"]
                + 0.03 * pbr_reg["env_wb"]
                + 0.02 * pbr_reg["mat_reg"]
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {steps}: {loss.item()}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.item())
            steps += 1

        sched.step()
        train_loss = total_loss / max(steps, 1)
        val_metrics = evaluate_subject(model, val_ds, device, lpips_fn=lpips_fn, use_residual=True)
        ep_s = time.perf_counter() - t_ep

        rec = {
            "epoch": epoch,
            "lr_head": float(opt.param_groups[1]["lr"]),
            "lr_backbone": float(opt.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "epoch_s": ep_s,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_s:.1f}s) | loss={train_loss:.4f} | "
            f"val_full={val_metrics['full_psnr']:.2f} dB | val_bbox={val_metrics['bbox_psnr']:.2f} dB | "
            f"val_fg={val_metrics['fg_psnr']:.2f} dB | val_ssim={val_metrics['bbox_ssim']:.4f} | "
            f"val_lpips={val_metrics['bbox_lpips']:.4f} | val_iou={val_metrics['mask_iou']:.3f}",
            flush=True,
        )

        ckpt_payload = {
            "model": model.state_dict(),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "epoch": epoch,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, args.out_dir / "last.pt")
        if val_metrics["bbox_psnr"] > best_bbox_psnr:
            best_bbox_psnr = val_metrics["bbox_psnr"]
            torch.save(ckpt_payload, args.out_dir / "best.pt")

        with open(args.out_dir / "train_log.json", "w") as f:
            json.dump({"history": history, "best_val_bbox_psnr": best_bbox_psnr}, f, indent=2)

    print(f"Done. Best val_bbox_PSNR={best_bbox_psnr:.2f} dB | saved to {args.out_dir}/best.pt", flush=True)


if __name__ == "__main__":
    main()
