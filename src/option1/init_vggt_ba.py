"""Phase 1: t=0 VGGT calibration + Schur-complement damped LM Bundle Adjustment + 3D rig alignment.

Implements the GGPT / MegaSaM geometric grounding pattern:
1. Run VGGT on V unposed RGB views at t=0 for initial extrinsics and intrinsics.
2. Extract multi-view tracks via SIFT + Lowe ratio test + Fundamental-matrix RANSAC.
   - At synchronized t=0 (frozen subject), set mask_foreground=False to use all multi-view cues.
   - For cross-timestamp async BA, set mask_foreground=True (MegaSaM-style human masking).
3. Run exact Schur-complement damped Levenberg-Marquardt BA (GPU float64) with outlier
   pre-filtering, Gaussian pose prior around w2c_init, gauge lock on view 0, and strict
   cost-decrease step acceptance (never diverges).
4. Align the initial 3D human rig (MHR / SMPL-X) into the BA-grounded world frame via Sim(3).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def _so3_exp(w: torch.Tensor) -> torch.Tensor:
    th2 = (w * w).sum(-1)[..., None, None]
    small = th2 < 1e-10
    th2s = torch.where(small, torch.ones_like(th2), th2)
    th = torch.sqrt(th2s)
    A = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / th)
    B = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / th2s)
    z = torch.zeros_like(w[..., 0])
    K = torch.stack([
        torch.stack([z, -w[..., 2], w[..., 1]], -1),
        torch.stack([w[..., 2], z, -w[..., 0]], -1),
        torch.stack([-w[..., 1], w[..., 0], z], -1),
    ], -2)
    I = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(K)
    return I + A * K + B * (K @ K)


def _so3_log(R: torch.Tensor) -> torch.Tensor:
    """Log map SO(3) -> so(3) for (..., 3, 3) rotation matrices."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_th = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-12, 1.0 - 1e-12)
    th = torch.acos(cos_th)
    vee = torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], dim=-1)
    small = th < 1e-6
    scale = torch.where(small, torch.full_like(th, 0.5), th / (2.0 * torch.sin(th).clamp(min=1e-12)))
    return vee * scale.unsqueeze(-1)


def extract_static_tracks(
    images_rgb: np.ndarray,
    fg_masks: Optional[np.ndarray] = None,
    max_keypoints: int = 4000,
    mask_foreground: bool = False,
    ratio_thresh: float = 0.80,
    ransac_px: float = 2.0,
    min_inliers: int = 12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Extract RANSAC-verified multi-view 2D tracks using SIFT + Lowe ratio + FM_RANSAC.

    Args:
        images_rgb: (V, H, W, 3) uint8
        fg_masks: optional (V, H, W) float/bool where >0.5 marks foreground human
        mask_foreground: if True and fg_masks is given, ignore human foreground keypoints
                         (use True for cross-timestamp async BA, False for sync t=0)

    Returns:
        cam_idx: (M,) long
        pt_idx: (M,) long
        uv_obs: (M, 2) float64 pixel coords
        num_pts: int
    """
    V = images_rgb.shape[0]
    sift = cv2.SIFT_create(nfeatures=max_keypoints)
    kps_list, des_list = [], []
    for v in range(V):
        gray = cv2.cvtColor(images_rgb[v], cv2.COLOR_RGB2GRAY)
        mask_u8 = None
        if mask_foreground and fg_masks is not None:
            mask_u8 = ((fg_masks[v] < 0.5).astype(np.uint8)) * 255
        kps, des = sift.detectAndCompute(gray, mask_u8)
        kps_list.append(kps or [])
        des_list.append(des)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def find(x: Tuple[int, int]) -> Tuple[int, int]:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(V):
        if des_list[i] is None or len(des_list[i]) < 12:
            continue
        for j in range(i + 1, V):
            if des_list[j] is None or len(des_list[j]) < 12:
                continue
            raw_matches = bf.knnMatch(des_list[i], des_list[j], k=2)
            good = []
            for pair in raw_matches:
                if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
                    good.append(pair[0])
            if len(good) < min_inliers:
                continue
            pts1 = np.array([kps_list[i][m.queryIdx].pt for m in good], dtype=np.float64)
            pts2 = np.array([kps_list[j][m.trainIdx].pt for m in good], dtype=np.float64)
            _, inl = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, ransac_px, 0.999)
            if inl is None:
                continue
            inl = inl.ravel().astype(bool)
            if int(inl.sum()) < min_inliers:
                continue
            for m, ok in zip(good, inl):
                if ok:
                    union((i, m.queryIdx), (j, m.trainIdx))

    groups: Dict[Tuple[int, int], list] = {}
    for node in list(parent.keys()):
        r = find(node)
        groups.setdefault(r, []).append(node)

    cam_idx, pt_idx, uv_obs = [], [], []
    pid = 0
    for nodes in groups.values():
        views_seen = {v for v, _ in nodes}
        if len(views_seen) < 2:
            continue
        # Reject conflicting tracks that merge two distinct keypoints from the same view
        if len(views_seen) != len(nodes):
            continue
        for v, kidx in nodes:
            x, y = kps_list[v][kidx].pt
            cam_idx.append(v)
            pt_idx.append(pid)
            uv_obs.append([x, y])
        pid += 1

    if pid == 0:
        return (
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.empty(0, 2, dtype=torch.float64),
            0,
        )
    return (
        torch.tensor(cam_idx, dtype=torch.long),
        torch.tensor(pt_idx, dtype=torch.long),
        torch.tensor(uv_obs, dtype=torch.float64),
        pid,
    )


def triangulate_points(
    w2c: torch.Tensor,
    K: torch.Tensor,
    cam_idx: torch.Tensor,
    pt_idx: torch.Tensor,
    uv_obs: torch.Tensor,
    num_pts: int,
) -> torch.Tensor:
    """Linear DLT triangulation in float64."""
    device = w2c.device
    P = K @ w2c[:, :3, :]  # (V, 3, 4)
    A = torch.zeros(num_pts, 4, 4, dtype=torch.float64, device=device)
    Pv = P[cam_idx]  # (M, 3, 4)
    u, v = uv_obs[:, 0:1], uv_obs[:, 1:2]
    r1 = u * Pv[:, 2:3, :] - Pv[:, 0:1, :]
    r2 = v * Pv[:, 2:3, :] - Pv[:, 1:2, :]
    outer = r1.transpose(1, 2) @ r1 + r2.transpose(1, 2) @ r2  # (M, 4, 4)
    A.index_add_(0, pt_idx, outer)
    _, _, Vh = torch.linalg.svd(A)
    X_hom = Vh[:, -1, :]
    denom = X_hom[:, 3:4]
    denom = torch.where(denom.abs() < 1e-12, torch.full_like(denom, 1e-12), denom)
    return X_hom[:, :3] / denom


def _huber_cost(res: torch.Tensor, delta: float) -> torch.Tensor:
    r = res.norm(dim=-1)
    return torch.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta)).sum()


def _reproject(w2c: torch.Tensor, K64: torch.Tensor, X: torch.Tensor, cam_idx: torch.Tensor, pt_idx: torch.Tensor):
    R = w2c[cam_idx, :3, :3]
    t = w2c[cam_idx, :3, 3]
    Xc = torch.bmm(R, X[pt_idx].unsqueeze(-1)).squeeze(-1) + t
    z = Xc[:, 2]
    z_safe = torch.where(z > 1e-4, z, torch.full_like(z, 1e-4))
    Kv = K64[cam_idx]
    u_pred = Kv[:, 0, 0] * (Xc[:, 0] / z_safe) + Kv[:, 0, 2]
    v_pred = Kv[:, 1, 1] * (Xc[:, 1] / z_safe) + Kv[:, 1, 2]
    return Xc, z, Kv, R, torch.stack([u_pred, v_pred], dim=-1)


def motion_masked_bundle_adjustment(
    w2c_init: torch.Tensor,
    K: torch.Tensor,
    cam_idx: torch.Tensor,
    pt_idx: torch.Tensor,
    uv_obs: torch.Tensor,
    num_pts: int,
    iters: int = 20,
    huber_px: float = 2.0,
    max_init_reproj_px: float = 60.0,
    sig_rot_deg: float = 10.0,
    sig_t_m: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact Schur-complement damped Levenberg-Marquardt BA (GPU float64).

    Holds view 0 fixed as gauge, pre-filters bad triangulated tracks, adds a weak Gaussian
    prior around w2c_init, and accepts steps only on strict cost decrease.
    """
    empty_stats: Dict[str, float] = {
        "num_tracks": 0,
        "num_obs": 0,
        "init_reproj_px": float("nan"),
        "final_reproj_px": float("nan"),
        "accepted_steps": 0,
    }
    if num_pts < 6 or w2c_init.shape[0] < 2 or cam_idx.numel() == 0:
        return w2c_init, empty_stats

    device = w2c_init.device
    w2c0 = w2c_init.to(torch.float64).clone()
    w2c = w2c0.clone()
    K64 = K.to(torch.float64)
    cam_idx = cam_idx.to(device)
    pt_idx = pt_idx.to(device)
    uv_obs = uv_obs.to(device, dtype=torch.float64)

    # Initial triangulation and strict outlier pre-filtering
    X_all = triangulate_points(w2c, K64, cam_idx, pt_idx, uv_obs, num_pts)
    _, z0, _, _, uv0 = _reproject(w2c, K64, X_all, cam_idx, pt_idx)
    err0 = (uv0 - uv_obs).norm(dim=-1)

    keep_pt = torch.ones(num_pts, dtype=torch.bool, device=device)
    for p in range(num_pts):
        m = pt_idx == p
        if int(m.sum()) < 2:
            keep_pt[p] = False
            continue
        if (z0[m] <= 0.1).any():
            keep_pt[p] = False
            continue
        if torch.median(err0[m]) >= max_init_reproj_px:
            keep_pt[p] = False

    valid_obs = keep_pt[pt_idx] & (z0 > 0.1) & (err0 < max_init_reproj_px * 2.0)
    cam_idx = cam_idx[valid_obs]
    pt_idx_old = pt_idx[valid_obs]
    uv_obs = uv_obs[valid_obs]

    # Re-index surviving points compactly (must have >= 2 observations)
    if cam_idx.numel() == 0:
        return w2c_init, empty_stats
    uniq_pts, inv_idx, counts = torch.unique(pt_idx_old, return_inverse=True, return_counts=True)
    good_u = counts >= 2
    if int(good_u.sum()) < 6:
        return w2c_init, empty_stats

    obs_mask = good_u[inv_idx]
    cam_idx = cam_idx[obs_mask]
    pt_idx_old = pt_idx_old[obs_mask]
    uv_obs = uv_obs[obs_mask]
    uniq_pts, pt_idx = torch.unique(pt_idx_old, return_inverse=True)
    num_pts = int(uniq_pts.numel())
    X = triangulate_points(w2c, K64, cam_idx, pt_idx, uv_obs, num_pts)

    V = w2c.shape[0]
    sig_r = np.deg2rad(sig_rot_deg)
    prior_diag = torch.tensor(
        [1.0 / (sig_r ** 2)] * 3 + [1.0 / (sig_t_m ** 2)] * 3,
        dtype=torch.float64,
        device=device,
    )
    prior_vec = prior_diag.repeat(V)

    def eval_cost(w2c_cur: torch.Tensor, X_cur: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, z_cur, _, _, uv_cur = _reproject(w2c_cur, K64, X_cur, cam_idx, pt_idx)
        res_cur = uv_cur - uv_obs
        data_cost = _huber_cost(res_cur, huber_px)
        e_r = _so3_log(torch.bmm(w2c_cur[:, :3, :3], w2c0[:, :3, :3].transpose(-1, -2)))
        e_t = w2c_cur[:, :3, 3] - w2c0[:, :3, 3]
        e_c = torch.cat([e_r, e_t], dim=-1).reshape(-1)
        prior_cost = 0.5 * (prior_vec * e_c * e_c).sum()
        med_err = torch.median(res_cur.norm(dim=-1))
        return data_cost + prior_cost, med_err, z_cur

    cur_cost, init_med_err, _ = eval_cost(w2c, X)
    lam = 1e-3
    accepted = 0
    M = int(cam_idx.numel())

    for _ in range(iters):
        Xc, z, Kv, R, uv_pred = _reproject(w2c, K64, X, cam_idx, pt_idx)
        res = uv_pred - uv_obs  # (M, 2)
        err = res.norm(dim=-1)
        w = torch.where(err <= huber_px, torch.ones_like(err), huber_px / err.clamp(min=1e-12))

        fx, fy = Kv[:, 0, 0], Kv[:, 1, 1]
        x, y = Xc[:, 0], Xc[:, 1]
        z_s = z.clamp(min=1e-4)
        inv_z = 1.0 / z_s
        inv_z2 = inv_z * inv_z

        J_proj = torch.zeros(M, 2, 3, dtype=torch.float64, device=device)
        J_proj[:, 0, 0] = fx * inv_z
        J_proj[:, 0, 2] = -fx * x * inv_z2
        J_proj[:, 1, 1] = fy * inv_z
        J_proj[:, 1, 2] = -fy * y * inv_z2

        # Left-perturbation w2c_cand = Exp(dC) @ w2c => d(Xc)/d(omega, rho) = [-[Xc]_x, I]
        zx = torch.zeros_like(x)
        skew_Xc = torch.stack([
            torch.stack([zx, -z_s, y], -1),
            torch.stack([z_s, zx, -x], -1),
            torch.stack([-y, x, zx], -1),
        ], -2)
        I3 = torch.eye(3, dtype=torch.float64, device=device).expand_as(skew_Xc)
        J_cam = torch.bmm(J_proj, torch.cat([-skew_Xc, I3], dim=-1))  # (M, 2, 6)
        J_pt = torch.bmm(J_proj, R)                                    # (M, 2, 3)

        w2 = w.unsqueeze(-1).unsqueeze(-1)
        w_res = (w.unsqueeze(-1) * res).unsqueeze(-1)

        # Accumulate normal equations
        H_cc = torch.zeros(6 * V, 6 * V, dtype=torch.float64, device=device)
        b_c = torch.zeros(6 * V, dtype=torch.float64, device=device)
        H_pp = torch.zeros(num_pts, 3, 3, dtype=torch.float64, device=device)
        b_p = torch.zeros(num_pts, 3, dtype=torch.float64, device=device)

        Jcc_blk = torch.bmm(J_cam.transpose(1, 2), w2 * J_cam)  # (M, 6, 6)
        bc_blk = torch.bmm(J_cam.transpose(1, 2), w_res).squeeze(-1)  # (M, 6)
        H_pp.index_add_(0, pt_idx, torch.bmm(J_pt.transpose(1, 2), w2 * J_pt))
        b_p.index_add_(0, pt_idx, torch.bmm(J_pt.transpose(1, 2), w_res).squeeze(-1))

        # Fill camera diagonal blocks
        for v in range(V):
            mv = cam_idx == v
            if mv.any():
                s = 6 * v
                H_cc[s : s + 6, s : s + 6] += Jcc_blk[mv].sum(dim=0)
                b_c[s : s + 6] += bc_blk[mv].sum(dim=0)

        # Fill camera-point coupling H_cp: (num_pts, 6*V, 3) is small for V<=16 and num_pts<=4000;
        # use flat (6V, 3P) for exact Schur complement via per-point batched inverse.
        H_cp = torch.zeros(num_pts, 6 * V, 3, dtype=torch.float64, device=device)
        Jcp_blk = torch.bmm(J_cam.transpose(1, 2), w2 * J_pt)  # (M, 6, 3)
        for v in range(V):
            mv = cam_idx == v
            if mv.any():
                s = 6 * v
                H_cp[:, s : s + 6, :].index_add_(0, pt_idx[mv], Jcp_blk[mv])

        # Add pose prior around w2c_init
        e_r = _so3_log(torch.bmm(w2c[:, :3, :3], w2c0[:, :3, :3].transpose(-1, -2)))
        e_t = w2c[:, :3, 3] - w2c0[:, :3, 3]
        e_c = torch.cat([e_r, e_t], dim=-1).reshape(-1)
        H_cc += torch.diag(prior_vec)
        b_c += prior_vec * e_c

        # Damped LM diagonal
        H_cc_d = H_cc + lam * torch.eye(6 * V, dtype=torch.float64, device=device)
        H_pp_d = H_pp + lam * torch.eye(3, dtype=torch.float64, device=device).unsqueeze(0)

        try:
            H_pp_inv = torch.linalg.inv(H_pp_d)  # (P, 3, 3)
            # Schur complement: H_schur = H_cc_d - sum_p H_cp[p] @ H_pp_inv[p] @ H_cp[p]^T
            tmp = torch.bmm(H_cp, H_pp_inv)  # (P, 6V, 3)
            H_schur = H_cc_d - torch.einsum("pai,pbi->ab", tmp, H_cp)
            b_schur = b_c - torch.einsum("pai,pi->a", tmp, b_p)

            # Gauge lock view 0 (indices 0..5)
            H_schur[:6, :] = 0.0
            H_schur[:, :6] = 0.0
            H_schur[:6, :6] = torch.eye(6, dtype=torch.float64, device=device)
            b_schur[:6] = 0.0

            dC = -torch.linalg.solve(H_schur, b_schur)  # (6V,)
            # Back-substitute points: dX = -H_pp_inv (b_p + H_pc @ dC)
            H_pc_dC = torch.einsum("pai,a->pi", H_cp, dC)
            dX = -torch.bmm(H_pp_inv, (b_p + H_pc_dC).unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            lam = min(lam * 10.0, 1e6)
            continue

        dC_v = dC.view(V, 6)
        dR = _so3_exp(dC_v[:, :3])
        dt = dC_v[:, 3:6]
        w2c_cand = w2c.clone()
        w2c_cand[:, :3, :3] = torch.bmm(dR, w2c[:, :3, :3])
        w2c_cand[:, :3, 3] = torch.bmm(dR, w2c[:, :3, 3].unsqueeze(-1)).squeeze(-1) + dt
        X_cand = X + dX

        cand_cost, cand_med_err, cand_z = eval_cost(w2c_cand, X_cand)
        if torch.isfinite(cand_cost) and (cand_z > 0.05).all() and (cand_cost < cur_cost):
            w2c = w2c_cand
            X = X_cand
            cur_cost = cand_cost
            lam = max(lam * 0.5, 1e-6)
            accepted += 1
            if float(dC.norm().item()) < 1e-7:
                break
        else:
            lam = min(lam * 5.0, 1e6)
            if lam >= 1e6:
                break

    _, final_med_err, _ = eval_cost(w2c, X)
    stats = {
        "num_tracks": num_pts,
        "num_obs": M,
        "init_reproj_px": float(init_med_err.item()),
        "final_reproj_px": float(final_med_err.item()),
        "accepted_steps": accepted,
    }
    return w2c.to(w2c_init.dtype), stats


@torch.no_grad()
def run_vggt_init(
    images: torch.Tensor,
    vggt_ckpt: Optional[Path] = None,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run VGGT-1B on (V, 3, H, W) [0, 1] RGB views to obtain initial (w2c, K).

    Returns:
        w2c: (V, 4, 4) float32
        K: (V, 3, 3) float32
    """
    vggt_root = str(ROOT / "third_party" / "vggt")
    if vggt_root not in sys.path:
        sys.path.insert(0, vggt_root)
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if vggt_ckpt is not None and vggt_ckpt.exists():
        model = VGGT()
        try:
            state = torch.load(vggt_ckpt, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(vggt_ckpt, map_location="cpu")
        model.load_state_dict(state, strict=False)
    else:
        model = VGGT.from_pretrained("facebook/VGGT-1B")
    model = model.to(device).eval()

    V, _, H, W = images.shape
    # VGGT expects multiples of 14
    Ht = max(14, (H // 14) * 14)
    Wt = max(14, (W // 14) * 14)
    inp = F.interpolate(images.to(device), size=(Ht, Wt), mode="bilinear", align_corners=False)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        preds = model(inp[None])
        extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], (Ht, Wt))

    extri = extri.squeeze(0).float()  # (V, 3, 4) w2c
    intri = intri.squeeze(0).float()  # (V, 3, 3)
    intri[:, 0, :] *= float(W) / float(Wt)
    intri[:, 1, :] *= float(H) / float(Ht)

    w2c = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(V, 1, 1)
    w2c[:, :3, :4] = extri
    return w2c, intri


def align_sim3_umeyama(src: torch.Tensor, dst: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align src (N, 3) to dst (N, 3) via Sim(3): dst ≈ s * R @ src + t."""
    mu_s = src.mean(dim=0, keepdim=True)
    mu_d = dst.mean(dim=0, keepdim=True)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / src.shape[0]
    U, S, Vh = torch.linalg.svd(cov)
    D = torch.eye(3, dtype=src.dtype, device=src.device)
    if torch.linalg.det(U @ Vh) < 0:
        D[-1, -1] = -1.0
    R = U @ D @ Vh
    var_s = (sc * sc).sum() / src.shape[0]
    scale = (S * torch.diag(D)).sum() / var_s.clamp(min=1e-8)
    t = mu_d.squeeze(0) - scale * (R @ mu_s.squeeze(0))
    return scale, R, t


def apply_sim3_to_w2c(w2c: torch.Tensor, scale: torch.Tensor, R_al: torch.Tensor, t_al: torch.Tensor) -> torch.Tensor:
    """Transform camera w2c matrices from src world frame into dst world frame via Sim(3)."""
    c2w = torch.linalg.inv(w2c)
    R_c2w = c2w[:, :3, :3]
    c_pos = c2w[:, :3, 3]
    R_new = torch.matmul(R_al.unsqueeze(0), R_c2w)
    c_new = scale * torch.matmul(R_al.unsqueeze(0), c_pos.unsqueeze(-1)).squeeze(-1) + t_al.unsqueeze(0)
    c2w_new = torch.eye(4, dtype=w2c.dtype, device=w2c.device).unsqueeze(0).repeat(w2c.shape[0], 1, 1)
    c2w_new[:, :3, :3] = R_new
    c2w_new[:, :3, 3] = c_new
    return torch.linalg.inv(c2w_new)
