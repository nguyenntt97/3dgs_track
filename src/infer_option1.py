#!/usr/bin/env python3
"""Full zero-shot evaluation, PBR decomposition, environment relighting gallery, and latency benchmark."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "third_party" / "RaDe-GS") not in sys.path:
    sys.path.insert(0, str(ROOT / "third_party" / "RaDe-GS"))

from lpipsPyTorch.modules.lpips import LPIPS

from option1.init_vggt_ba import (
    align_sim3_umeyama,
    apply_sim3_to_w2c,
    extract_static_tracks,
    motion_masked_bundle_adjustment,
    run_vggt_init,
)
from option1.mvhumannet_dataset import MVHumanNetSequenceDataset
from option1.pbr_relight import make_preset_env_maps
from option1.pipeline import Option1Human4DGSPipeline
from option1.rade_renderer import render_gaussians
from option1.rig_skinning import compute_vertex_frames, skin_canonical_gaussians


def ssim_score(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> float:
    _, h, w = img1.shape
    ws = min(window_size, h, w)
    if ws % 2 == 0:
        ws = max(1, ws - 1)
    if ws < 3:
        return 1.0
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
    return float(ssim_map.mean().item())


def fg_bbox(mask: torch.Tensor, pad: int = 20):
    _, H, W = mask.shape
    ys, xs = torch.where(mask[0] > 0.5)
    if ys.numel() == 0:
        return 0, H, 0, W
    return (
        max(0, int(ys.min().item()) - pad),
        min(H, int(ys.max().item()) + 1 + pad),
        max(0, int(xs.min().item()) - pad),
        min(W, int(xs.max().item()) + 1 + pad),
    )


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
    bbox_ssim = ssim_score(pred_crop, gt_crop)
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


def cam_pose_err(w2c_pred: torch.Tensor, w2c_gt: torch.Tensor):
    cp = torch.linalg.inv(w2c_pred)[:, :3, 3]
    cr = torch.linalg.inv(w2c_gt)[:, :3, 3]
    s, Ral, tal = align_sim3_umeyama(cp, cr)
    wa = apply_sim3_to_w2c(w2c_pred, s, Ral, tal)
    ca = torch.linalg.inv(wa)[:, :3, 3]
    pos_err_cm = float((ca - cr).norm(dim=-1).mean().item() * 100.0)
    Rp = torch.linalg.inv(wa)[:, :3, :3]
    Rr = torch.linalg.inv(w2c_gt)[:, :3, :3]
    Rd = Rp @ Rr.transpose(-1, -2)
    tr = Rd[:, 0, 0] + Rd[:, 1, 1] + Rd[:, 2, 2]
    rot_err_deg = float(torch.rad2deg(torch.acos(((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))).mean().item())
    return pos_err_cm, rot_err_deg, float(s.item()), wa


def save_strip(out_path: Path, panels: List[torch.Tensor], gt_mask: torch.Tensor, pad: int = 24) -> None:
    y0, y1, x0, x1 = fg_bbox(gt_mask, pad=pad)
    crops = [p[:, y0:y1, x0:x1].clamp(0.0, 1.0) for p in panels]
    strip = torch.cat(crops, dim=2)
    arr = (strip.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out_path)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject", type=str, default="100007", help="Held-out test subject ID")
    ap.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data/mvhumannet/48cam/MVHumanNet_Part_01/extracted",
    )
    ap.add_argument("--ckpt", type=Path, default=ROOT / "outputs/option1_pbr_v2/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/option1_pbr_v2")
    ap.add_argument("--num-views", type=int, default=8)
    ap.add_argument("--num-eval-views", type=int, default=4)
    ap.add_argument("--image-scale", type=float, default=0.5)
    ap.add_argument("--frame-stride", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=30)
    ap.add_argument("--num-offset-gaussians", type=int, default=1)
    ap.add_argument("--no-subdivide", action="store_true")
    ap.add_argument("--use-vggt-ba", action="store_true", help="Run VGGT-1B + Schur-complement BA at t=0")
    ap.add_argument("--vggt-ckpt", type=Path, default=None)
    ap.add_argument("--no-residual", action="store_true", help="Run only pure-LBS ablation")
    ap.add_argument("--save-vis", type=int, default=4, help="Number of decomposition / relighting strips to save")
    return ap.parse_args()


@torch.no_grad()
def eval_loop(
    model: Option1Human4DGSPipeline,
    ds: MVHumanNetSequenceDataset,
    K_in: torch.Tensor,
    w2c_in: torch.Tensor,
    K_ev: torch.Tensor,
    w2c_ev: torch.Tensor,
    device: torch.device,
    lpips_fn: LPIPS | None,
    use_residual: bool,
    save_vis_dir: Path | None = None,
    save_relight_dir: Path | None = None,
    save_vis_count: int = 0,
    measure_timing: bool = False,
) -> Dict[str, object]:
    f0 = ds[0]
    n_in = int(f0["num_input_views"])
    img0 = f0["images"][:n_in].to(device)
    msk0 = f0["masks"][:n_in].to(device)
    v0 = f0["vertices"].to(device)
    faces = f0["faces"].to(device)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t_init0 = time.perf_counter()
    canon = model.init_canonical(img0 * msk0, K_in, w2c_in, v0, faces, masks0=msk0)
    torch.cuda.synchronize()
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    n_gauss = int(canon.local_offsets.shape[0])

    preset_envs = make_preset_env_maps(device) if save_relight_dir is not None else {}
    preset_caches = {name: model.prepare_env(env_override=em) for name, em in preset_envs.items()}

    # Warmup
    gs_w = model.forward_live(canon, v0, faces, img0 * msk0, K_in, w2c_in, msk0, use_residual=use_residual)
    _ = model.shade_for_view(gs_w, w2c_ev[0])
    torch.cuda.synchronize()

    agg = {
        "full_psnr": [], "bbox_psnr": [], "fg_psnr": [],
        "bbox_ssim": [], "bbox_lpips": [], "mask_iou": [],
    }
    stage_ms: Dict[str, List[float]] = {"lbs": [], "fpn": [], "residual": [], "pbr_shade": [], "render": [], "total": []}
    vis_indices = set(np.linspace(0, max(len(ds) - 1, 0), min(save_vis_count, len(ds))).round().astype(int).tolist()) if (save_vis_dir or save_relight_dir) else set()
    vram_t0_mb = 0.0
    vram_tlast_mb = 0.0

    for t in range(len(ds)):
        ft = ds[t]
        img_in = ft["images"][:n_in].to(device)
        msk_in = ft["masks"][:n_in].to(device)
        img_ev = ft["images"][n_in:].to(device)
        msk_ev = ft["masks"][n_in:].to(device)
        vt = ft["vertices"].to(device)
        V_ev, _, H, W = img_ev.shape

        if measure_timing:
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            ev[0].record()
            vt_s, ft_s = model._prep_mesh(vt, faces)
            target_frames, _ = compute_vertex_frames(vt_s, ft_s)
            xyz_lbs, rot_lbs = skin_canonical_gaussians(
                canon.local_offsets, canon.local_rot_quat, canon.parent_vidx, vt_s, target_frames
            )
            ev[1].record()
            if use_residual:
                live_feat_maps = model.encoder(img_in * msk_in)
                ev[2].record()
                gs = model.residual_head(
                    xyz_lbs=xyz_lbs,
                    rot_lbs=rot_lbs,
                    canon=canon,
                    target_frames=target_frames,
                    live_images=img_in * msk_in,
                    live_feat_maps=live_feat_maps,
                    K=K_in,
                    w2c=w2c_in,
                    masks=msk_in,
                )
            else:
                ev[2].record()
                parent_R = target_frames[canon.parent_vidx]
                normals_world = F.normalize(
                    torch.bmm(parent_R, canon.normal_local.unsqueeze(-1)).squeeze(-1), dim=-1, eps=1e-6
                )
                gs = {
                    "means3D": xyz_lbs,
                    "rotations": rot_lbs,
                    "scales": canon.scales,
                    "opacities": canon.opacities,
                    "albedo": canon.albedo,
                    "roughness": canon.roughness,
                    "metallic": canon.metallic,
                    "ao": canon.ao,
                    "normals_world": normals_world,
                    "live_global_feat": None,
                }
            ev[3].record()
            env_cache = model.prepare_env(global_feat=gs.get("live_global_feat"))
            cols0, _, _ = model.shade_for_view(gs, w2c_ev[0], env_cache=env_cache)
            ev[4].record()
            out0 = render_gaussians(
                gs["means3D"], gs["scales"], gs["rotations"], gs["opacities"], None,
                K_ev[0], w2c_ev[0], W, H, colors_precomp=cols0,
            )
            ev[5].record()
            torch.cuda.synchronize()
            stage_ms["lbs"].append(ev[0].elapsed_time(ev[1]))
            stage_ms["fpn"].append(ev[1].elapsed_time(ev[2]))
            stage_ms["residual"].append(ev[2].elapsed_time(ev[3]))
            stage_ms["pbr_shade"].append(ev[3].elapsed_time(ev[4]))
            stage_ms["render"].append(ev[4].elapsed_time(ev[5]))
            stage_ms["total"].append(ev[0].elapsed_time(ev[5]))

            outs = [out0]
            for v in range(1, V_ev):
                cv, _, _ = model.shade_for_view(gs, w2c_ev[v], env_cache=env_cache)
                outs.append(
                    render_gaussians(
                        gs["means3D"], gs["scales"], gs["rotations"], gs["opacities"], None,
                        K_ev[v], w2c_ev[v], W, H, colors_precomp=cv,
                    )
                )
        else:
            gs = model.forward_live(
                canon, vt, faces, img_in * msk_in, K_in, w2c_in, msk_in, use_residual=use_residual
            )
            env_cache = model.prepare_env(global_feat=gs.get("live_global_feat"))
            outs = []
            for v in range(V_ev):
                cv, _, _ = model.shade_for_view(gs, w2c_ev[v], env_cache=env_cache)
                outs.append(
                    render_gaussians(
                        gs["means3D"], gs["scales"], gs["rotations"], gs["opacities"], None,
                        K_ev[v], w2c_ev[v], W, H, colors_precomp=cv,
                    )
                )

        if t == 0:
            vram_t0_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if t == len(ds) - 1:
            vram_tlast_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

        for v in range(V_ev):
            m = compute_metrics(outs[v]["render"], outs[v]["alpha"], img_ev[v] * msk_ev[v], msk_ev[v], lpips_fn=lpips_fn)
            for k, val in m.items():
                agg[k].append(val)

        if t in vis_indices:
            if save_vis_dir is not None:
                intr = model.render_intrinsic_maps(gs, K_ev[0], w2c_ev[0], W, H)
                save_strip(
                    save_vis_dir / f"frame_{ft['frame_idx']:04d}_view_{ds.eval_view_names[0]}.png",
                    [img_ev[0] * msk_ev[0], outs[0]["render"], intr["albedo"], intr["normal"], intr["ao_rough"]],
                    msk_ev[0],
                )
            if save_relight_dir is not None:
                panels = [outs[0]["render"]]
                for env_name in ("warm_sunset", "cool_studio_rim", "overhead_spotlight", "green_forest"):
                    col_r, _, _ = model.shade_for_view(gs, w2c_ev[0], env_cache=preset_caches[env_name])
                    out_r = render_gaussians(
                        gs["means3D"], gs["scales"], gs["rotations"], gs["opacities"], None,
                        K_ev[0], w2c_ev[0], W, H, colors_precomp=col_r,
                    )
                    panels.append(out_r["render"])
                save_strip(
                    save_relight_dir / f"relight_frame_{ft['frame_idx']:04d}_view_{ds.eval_view_names[0]}.png",
                    panels,
                    msk_ev[0],
                )

    res: Dict[str, object] = {
        "init_ms": init_ms,
        "num_gaussians": n_gauss,
        "metrics": {k: float(np.mean(v)) for k, v in agg.items()},
        "peak_vram_t0_mb": vram_t0_mb,
        "peak_vram_tlast_mb": vram_tlast_mb,
        "gaussian_stats": {
            "opacity_median": float(canon.opacities.median().item()),
            "opacity_frac_lt_01": float((canon.opacities < 0.1).float().mean().item()),
            "scale_median_mm": float(canon.scales.median().item() * 1000.0),
            "albedo_mean": [float(x) for x in canon.albedo.mean(dim=0).cpu().tolist()],
            "roughness_mean": float(canon.roughness.mean().item()),
            "metallic_mean": float(canon.metallic.mean().item()),
            "ao_mean": float(canon.ao.mean().item()),
        },
    }
    if measure_timing and stage_ms["total"]:
        mean_tot = float(np.mean(stage_ms["total"]))
        res["timing_ms"] = {k: float(np.mean(v)) for k, v in stage_ms.items()}
        res["fps"] = float(1000.0 / max(mean_tot, 1e-6))
    return res


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ds = MVHumanNetSequenceDataset(
        args.data_root / args.subject,
        num_views=args.num_views,
        num_eval_views=args.num_eval_views,
        image_scale=args.image_scale,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
    )
    assert set(ds.input_view_names).isdisjoint(set(ds.eval_view_names))

    n_off = args.num_offset_gaussians
    subdivide = not args.no_subdivide
    ckpt_state = None
    if args.ckpt.exists():
        try:
            ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(args.ckpt, map_location=device)
        ckpt_state = ckpt["model"]
        if isinstance(ckpt.get("args"), dict):
            if "num_offset_gaussians" in ckpt["args"]:
                n_off = int(ckpt["args"]["num_offset_gaussians"])
            if "no_subdivide" in ckpt["args"]:
                subdivide = not bool(ckpt["args"]["no_subdivide"])
        print(f"Loaded checkpoint: {args.ckpt} (epoch={ckpt.get('epoch')}, offsets={n_off}, subdivide={subdivide})")
    else:
        print(f"Warning: checkpoint not found at {args.ckpt}; running with random weights.")

    model = Option1Human4DGSPipeline(
        feat_dim=64, hidden_dim=128, num_offset_gaussians=n_off, subdivide=subdivide
    ).to(device).eval()
    if ckpt_state is not None:
        model.load_state_dict(ckpt_state)

    lpips_fn = LPIPS("alex", "0.1").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    f0 = ds[0]
    n_in = int(f0["num_input_views"])
    K_in = f0["K"][:n_in].to(device)
    w2c_in = f0["w2c"][:n_in].to(device)
    K_ev = f0["K"][n_in:].to(device)
    w2c_ev = f0["w2c"][n_in:].to(device)

    report: Dict[str, object] = {
        "subject": args.subject,
        "frames": len(ds),
        "input_views": ds.input_view_names,
        "eval_views": ds.eval_view_names,
        "image_hw": list(f0["images"].shape[-2:]),
        "ckpt": str(args.ckpt),
    }

    if not args.no_residual:
        res_full = eval_loop(
            model, ds, K_in, w2c_in, K_ev, w2c_ev, device,
            lpips_fn=lpips_fn,
            use_residual=True,
            save_vis_dir=args.out_dir / "vis",
            save_relight_dir=args.out_dir / "vis_relight",
            save_vis_count=args.save_vis,
            measure_timing=True,
        )
        report["with_residual"] = res_full
        m = res_full["metrics"]
        t = res_full["timing_ms"]
        print(
            f"[Test {args.subject} | Option 1 v2 PBR (with residual)] "
            f"G={res_full['num_gaussians']} | init={res_full['init_ms']:.1f} ms | "
            f"full={m['full_psnr']:.2f} dB | bbox={m['bbox_psnr']:.2f} dB | fg={m['fg_psnr']:.2f} dB | "
            f"ssim={m['bbox_ssim']:.4f} | lpips={m['bbox_lpips']:.4f} | iou={m['mask_iou']:.3f} | "
            f"lat={t['total']:.2f} ms ({res_full['fps']:.1f} FPS) "
            f"[lbs={t['lbs']:.2f}, fpn={t['fpn']:.2f}, res={t['residual']:.2f}, pbr={t['pbr_shade']:.2f}, ren={t['render']:.2f}] | "
            f"vram_t0={res_full['peak_vram_t0_mb']:.0f}MB vram_tlast={res_full['peak_vram_tlast_mb']:.0f}MB"
        )
        print(f"[Gaussian/PBR Stats] {res_full['gaussian_stats']}")

    res_lbs = eval_loop(
        model, ds, K_in, w2c_in, K_ev, w2c_ev, device,
        lpips_fn=lpips_fn,
        use_residual=False,
        measure_timing=True,
    )
    report["lbs_only"] = res_lbs
    ml = res_lbs["metrics"]
    tl = res_lbs["timing_ms"]
    print(
        f"[Test {args.subject} | Ablation: LBS-only (no residual)] "
        f"full={ml['full_psnr']:.2f} dB | bbox={ml['bbox_psnr']:.2f} dB | fg={ml['fg_psnr']:.2f} dB | "
        f"ssim={ml['bbox_ssim']:.4f} | lpips={ml['bbox_lpips']:.4f} | iou={ml['mask_iou']:.3f} | "
        f"lat={tl['total']:.2f} ms ({res_lbs['fps']:.1f} FPS)"
    )

    if args.use_vggt_ba:
        img0 = f0["images"][:n_in].to(device)
        msk0 = f0["masks"][:n_in].to(device)
        t_v0 = time.perf_counter()
        w2c_vggt, K_vggt = run_vggt_init(img0, vggt_ckpt=args.vggt_ckpt, device=str(device))
        torch.cuda.synchronize()
        vggt_ms = (time.perf_counter() - t_v0) * 1000.0

        pe_raw, ae_raw, s_raw, _ = cam_pose_err(w2c_vggt, w2c_in)
        imgs_u8 = (img0.permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)
        msks_np = msk0.squeeze(1).cpu().numpy()
        cam_idx, pt_idx, uv_obs, n_pts = extract_static_tracks(imgs_u8, fg_masks=msks_np, mask_foreground=False)
        t_ba0 = time.perf_counter()
        w2c_ba, ba_stats = motion_masked_bundle_adjustment(w2c_vggt, K_vggt, cam_idx, pt_idx, uv_obs, n_pts, iters=20)
        torch.cuda.synchronize()
        ba_ms = (time.perf_counter() - t_ba0) * 1000.0
        pe_ba, ae_ba, s_ba, w2c_ba_al = cam_pose_err(w2c_ba, w2c_in)

        print(f"[Phase 1] VGGT-1B ({vggt_ms:.0f} ms): pos_err={pe_raw:.2f} cm | rot_err={ae_raw:.2f} deg | scale={s_raw:.3f}")
        print(f"[Phase 1] VGGT+BA ({ba_ms:.0f} ms): pos_err={pe_ba:.2f} cm | rot_err={ae_ba:.2f} deg | scale={s_ba:.3f} | stats={ba_stats}")

        res_ba = eval_loop(
            model, ds, K_vggt, w2c_ba_al, K_ev, w2c_ev, device,
            lpips_fn=lpips_fn,
            use_residual=not args.no_residual,
            save_vis_dir=args.out_dir / "vis_vggt_ba",
            save_vis_count=min(2, args.save_vis),
            measure_timing=False,
        )
        mb = res_ba["metrics"]
        print(
            f"[Test {args.subject} | End-to-End with VGGT+BA input poses] "
            f"full={mb['full_psnr']:.2f} dB | bbox={mb['bbox_psnr']:.2f} dB | fg={mb['fg_psnr']:.2f} dB | "
            f"ssim={mb['bbox_ssim']:.4f} | lpips={mb['bbox_lpips']:.4f} | iou={mb['mask_iou']:.3f}"
        )
        report["phase1_vggt_ba"] = {
            "vggt_ms": vggt_ms,
            "ba_ms": ba_ms,
            "vggt_raw": {"pos_err_cm": pe_raw, "rot_err_deg": ae_raw, "scale": s_raw},
            "vggt_ba": {"pos_err_cm": pe_ba, "rot_err_deg": ae_ba, "scale": s_ba, "stats": ba_stats},
            "render_with_ba_poses": res_ba,
        }

    report_path = args.out_dir / "eval_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved evaluation report to {report_path}")


if __name__ == "__main__":
    main()
