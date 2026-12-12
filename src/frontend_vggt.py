#!/usr/bin/env python3
"""VGGT front-end for the Quest + GoPro bundle adjustment (VGGT's "COLMAP with BA" track pipeline, windowed).

VGGT's own BA export (third_party/vggt/demo_colmap.py --use_ba) runs VGGT for depth / confidence, then the
VGGSfM tracker (ALIKED + SuperPoint queries, fine tracking at 1024 px) for multi-view tracks. Here the same is done
on short windows of the recording so every window mixes all three streams:

  * frames from each stream within --span-s of the window centre (--per-stream each), a GoPro frame first,
  * plus --loop-frames images whose prior pose is close to the window's but recorded > --loop-min-dt-s away,
    so tracks also tie distant parts of the trajectory together.

Tracks with --vis-thresh visibility in >= 3 frames are exported (ba_common.py format, OpenCV pixel convention,
original image resolution). VGGT's own cameras / depth are not used for the BA: the metric Quest tracking is the
prior there, and ba_sync.py triangulates the points itself.

--model vggt uses VGGT-1B (facebook/VGGT-1B). --model omega uses VGGT-Omega for the depth / confidence that select
and filter the query points (Omega has no tracking head, so the tracks still come from the VGGSfM tracker, exactly
as in VGGT's own BA pipeline). Omega checkpoints are gated: https://huggingface.co/facebook/VGGT-Omega
Run in the radegs env:
  python src/frontend_vggt.py --dataset data/processed/X_radegs --out data/processed/X_ba/vggt
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ba_common import read_dataset, save_tracks, select_images, slot_ts, stream_of

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quest-interval", type=int, default=1)
    ap.add_argument("--gopro-interval", type=int, default=1)
    ap.add_argument("--max-time-s", type=float, default=None)
    ap.add_argument("--stride-s", type=float, default=1.0, help="window centre spacing")
    ap.add_argument("--span-s", type=float, default=2.0, help="window length")
    ap.add_argument("--per-stream", type=int, default=8)
    ap.add_argument("--loop-frames", type=int, default=6)
    ap.add_argument("--loop-min-dt-s", type=float, default=5.0)
    ap.add_argument("--loop-radius", type=float, default=1.5)
    ap.add_argument("--loop-angle-deg", type=float, default=35.0)
    ap.add_argument("--max-query-pts", type=int, default=2048)
    ap.add_argument("--query-frame-num", type=int, default=4)
    ap.add_argument("--vis-thresh", type=float, default=0.3)
    ap.add_argument("--no-fine-tracking", action="store_true")
    ap.add_argument("--model", choices=["vggt", "omega"], default="vggt",
                    help="vggt: VGGT-1B (HF facebook/VGGT-1B); omega: VGGT-Omega (needs --checkpoint)")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="VGGT-Omega checkpoint, e.g. vggt_omega_1b_512.pt (gated on HF facebook/VGGT-Omega)")
    ap.add_argument("--omega-res", type=int, default=512, help="VGGT-Omega input size (square, multiple of 16)")
    ap.add_argument("--load-res", type=int, default=1024)
    ap.add_argument("--max-points-num", type=int, default=32768, help="tracker chunk size (queries x frames); lower = less memory")
    return ap.parse_args()


def windows(images, a):
    t = np.array([slot_ts(im["name"]) for im in images], np.float64)
    st = np.array([stream_of(im["name"]) for im in images])
    C = np.array([im["c2w"][:3, 3] for im in images])
    Z = np.array([im["c2w"][:3, 2] for im in images])
    cos_th = np.cos(np.radians(a.loop_angle_deg))
    out = []
    for c in np.arange(t.min() + 500 * a.span_s, t.max() - 500 * a.span_s + 1, 1000 * a.stride_s):
        sel = []
        for s in ("gopro", "left", "right"):
            idx = np.where((st == s) & (np.abs(t - c) <= 500 * a.span_s))[0]
            idx = idx[np.argsort(t[idx])]
            if len(idx) > a.per_stream:
                idx = idx[np.linspace(0, len(idx) - 1, a.per_stream).round().astype(int)]
            sel += idx.tolist()
        g = [i for i in sel if st[i] == "gopro"]
        if not g:
            continue
        g0 = min(g, key=lambda i: abs(t[i] - c))
        sel = [g0] + [i for i in sel if i != g0]
        # loop-closure frames: close in prior position and heading, far in time; spread over time
        near = np.where((np.linalg.norm(C - C[g0], axis=1) < a.loop_radius) & (Z @ Z[g0] > cos_th)
                        & (np.abs(t - c) > 1000 * a.loop_min_dt_s))[0]
        if len(near) and a.loop_frames:
            near = near[np.argsort(t[near])]
            sel += near[np.linspace(0, len(near) - 1, min(a.loop_frames, len(near))).round().astype(int)].tolist()
        out.append(list(dict.fromkeys(sel)))
    return out


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from vggt.dependency.track_predict import predict_tracks
    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.load_fn import load_and_preprocess_images_square
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    cams, images = read_dataset(a.dataset)
    images = select_images(images, a.quest_interval, a.gopro_interval, a.max_time_s)
    wins = windows(images, a)
    print(f"[vggt] {len(images)} images, {len(wins)} windows, ~{np.mean([len(w) for w in wins]):.1f} frames each", flush=True)

    dev = "cuda"
    dtype = torch.bfloat16
    if a.model == "vggt":
        model = VGGT.from_pretrained("facebook/VGGT-1B").to(dev).eval()
    else:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.pose_enc import encoding_to_camera
        if a.checkpoint is None or not a.checkpoint.is_file():
            raise SystemExit("--model omega needs --checkpoint (request access at https://huggingface.co/facebook/VGGT-Omega)")
        model = VGGTOmega().eval()
        model.load_state_dict(torch.load(a.checkpoint, map_location="cpu"))
        model = model.to(dev)

    def depth_and_conf(imgs):
        """Per-window depth / confidence / camera from the chosen model, on a square grid (as predict_tracks expects)."""
        if a.model == "vggt":
            x = F.interpolate(imgs, size=(518, 518), mode="bilinear", align_corners=False)[None]
            with torch.autocast("cuda", dtype=dtype):
                tok, ps_idx = model.aggregator(x)
            pose_enc = model.camera_head(tok)[-1]
            extr, intr = pose_encoding_to_extri_intri(pose_enc, x.shape[-2:])
            depth, conf = model.depth_head(tok, x, ps_idx)
            depth = depth[0]
        else:
            x = F.interpolate(imgs, size=(a.omega_res, a.omega_res), mode="bilinear", align_corners=False)[None]
            pred = model(x)
            extr, intr = encoding_to_camera(pred["pose_enc"], x.shape[-2:])
            depth, conf = pred["depth"][0], pred["depth_conf"]
        return (extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy(),
                depth.float().cpu().numpy(), conf[0].float().cpu().numpy())


    names = [im["name"] for im in images]
    obs_img, obs_uv, obs_pt = [], [], []
    n_pts = 0
    t0 = time.time()
    for wi, win in enumerate(wins):
        paths = [str(a.dataset / "images" / names[i]) for i in win]
        imgs, coords = load_and_preprocess_images_square(paths, a.load_res)
        imgs = imgs.to(dev)
        with torch.no_grad():
            extr, intr, depth, conf = depth_and_conf(imgs)
        pts3d = unproject_depth_map_to_point_map(depth, extr, intr)
        torch.cuda.empty_cache()
        with torch.no_grad():
            tracks, vis, _, _, _ = predict_tracks(imgs, conf=conf, points_3d=pts3d, masks=None,
                                                  max_query_pts=a.max_query_pts, query_frame_num=a.query_frame_num,
                                                  keypoint_extractor="aliked+sp", fine_tracking=not a.no_fine_tracking,
                                                  max_points_num=a.max_points_num)
        # tracks: (S, N, 2) in the padded load_res square -> original pixels (OpenCV convention)
        coords = coords.cpu().numpy() if torch.is_tensor(coords) else np.asarray(coords)
        S, N = tracks.shape[:2]
        uv = np.empty_like(tracks, dtype=np.float64)
        valid = vis > a.vis_thresh
        for s in range(S):
            x1, y1, x2, y2, w, h = coords[s]
            sc = (x2 - x1) / w
            uv[s, :, 0] = (tracks[s, :, 0] + 0.5) / sc - 0.5 - x1 / sc
            uv[s, :, 1] = (tracks[s, :, 1] + 0.5) / sc - 0.5 - y1 / sc
            valid[s] &= (uv[s, :, 0] >= 0) & (uv[s, :, 0] <= w - 1) & (uv[s, :, 1] >= 0) & (uv[s, :, 1] <= h - 1)
        keep = valid.sum(0) >= 3
        for n in np.where(keep)[0]:
            for s in np.where(valid[:, n])[0]:
                obs_img.append(win[s])
                obs_uv.append(uv[s, n])
                obs_pt.append(n_pts)
            n_pts += 1
        if wi % 10 == 0 or wi == len(wins) - 1:
            el = time.time() - t0
            print(f"[vggt] window {wi + 1}/{len(wins)}: {S} frames, {keep.sum()} tracks; total {n_pts} points, "
                  f"{len(obs_img)} obs; {el:.0f} s (eta {el / (wi + 1) * (len(wins) - wi - 1):.0f} s)", flush=True)
        del imgs
        torch.cuda.empty_cache()

    used = sorted(set(obs_img))
    remap = {o: i for i, o in enumerate(used)}
    save_tracks(a.out / "tracks.npz", [names[i] for i in used], [remap[i] for i in obs_img], obs_uv, obs_pt,
                np.zeros((n_pts, 3)))
    oi = np.array([stream_of(names[i]) for i in obs_img])
    print(f"[vggt] {n_pts} points, {len(obs_img)} observations (" +
          ", ".join(f"{s} {(oi == s).sum()}" for s in ("left", "right", "gopro")) + f") -> {a.out / 'tracks.npz'}")


if __name__ == "__main__":
    main()
