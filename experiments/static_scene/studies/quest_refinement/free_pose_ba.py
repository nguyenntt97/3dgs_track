#!/usr/bin/env python3
"""Refinement candidate "free pose": sparse bundle adjustment with one free 6-DoF pose per training image.

ba_sync.py only lets the headset trajectory drift slowly (a correction every 0.5 s), so fast tracking errors stay in the
poses. This starts from a finished ba_sync.py run on the Quest cameras and solves every training image's pose together
with the points (Schur complement, Huber loss), with a prior that keeps poses near the trajectory.

One in ten tracks is left out of the solve. Those tracks, triangulated from the refined poses, measure whether the poses
really improved. Held-out images are never used; their pose is the trajectory pose plus the correction interpolated
between the two neighbouring training images of the same camera.

  python free_pose_ba.py --ba data/preprocessing_benchmark/ba/Q --out data/quest_refinement/ba/free
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from ba_common import load_tracks, read_dataset, slot_ts, stream_of, write_images_txt  # noqa: E402

DEV, DT = "cuda", torch.float64


def T(x, dt=DT):
    return torch.tensor(np.asarray(x), dtype=dt, device=DEV)


def skew(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([z, -w[..., 2], w[..., 1], w[..., 2], z, -w[..., 0], -w[..., 1], w[..., 0], z], -1).reshape(*w.shape[:-1], 3, 3)


def velocities(traj, t, stream, T_LR):
    """Camera-frame angular velocity and world velocity (per ms) of each image, from the refined trajectory."""
    ts, P = traj["t_ms"], traj["c2w_left"]
    dt = 12.0

    def at(q):
        i = np.clip(np.searchsorted(ts, q) - 1, 0, len(ts) - 2)
        a = (q - ts[i]) / (ts[i + 1] - ts[i])
        R0 = P[i, :3, :3]
        om = Rotation.from_matrix(np.einsum("nji,njk->nik", R0, P[i + 1, :3, :3])).as_rotvec()
        R = R0 @ Rotation.from_rotvec(a[:, None] * om).as_matrix()
        p = P[i, :3, 3] + a[:, None] * (P[i + 1, :3, 3] - P[i, :3, 3])
        r = stream == 1
        p[r] += R[r] @ T_LR[:3, 3]
        R[r] = R[r] @ T_LR[:3, :3]
        return R, p

    (R0, p0), (R1, p1) = at(t - dt), at(t + dt)
    return Rotation.from_matrix(np.einsum("nji,njk->nik", R0, R1)).as_rotvec() / (2 * dt), (p1 - p0) / (2 * dt)


def reproject(R, p, om, vel, K, rho, X, uv, want_jac=False):
    """Residual of world points X. Pose at the row's time: R*exp(om*s), p + vel*s, s = rho*(v-cy)/H."""
    s = (rho * (uv[:, 1] - K[:, 3]) / K[:, 4])[:, None]
    Rs = R @ (torch.eye(3, dtype=DT, device=DEV) + skew(om * s) + 0.5 * skew(om * s) @ skew(om * s))
    d = X - p - vel * s
    Xc = (Rs.transpose(1, 2) @ d[..., None])[..., 0]
    z = Xc[:, 2]
    r = torch.stack([K[:, 0] * Xc[:, 0] / z + K[:, 2] - uv[:, 0], K[:, 1] * Xc[:, 1] / z + K[:, 3] - uv[:, 1]], -1)
    if not want_jac:
        return r, z
    o = torch.zeros_like(z)
    Jp = torch.stack([torch.stack([K[:, 0] / z, o, -K[:, 0] * Xc[:, 0] / z ** 2], -1),
                      torch.stack([o, K[:, 1] / z, -K[:, 1] * Xc[:, 1] / z ** 2], -1)], 1)
    JX = Jp @ Rs.transpose(1, 2)
    # update: R <- exp(w) R (world frame, about the camera centre), p <- p + dt
    return r, z, torch.cat([JX @ skew(d), -JX], -1), JX


def triangulate(R, p, om, vel, K, rho, uv, img, pt, n, X=None, iters=8):
    """Robust multi-view triangulation of every point with fixed cameras (Gauss-Newton from the ray midpoint)."""
    if X is None:
        d = torch.stack([(uv[:, 0] - K[img, 2]) / K[img, 0], (uv[:, 1] - K[img, 3]) / K[img, 1], torch.ones_like(uv[:, 0])], -1)
        d = (R[img] @ d[..., None])[..., 0]
        d = d / d.norm(dim=-1, keepdim=True)
        M = torch.eye(3, dtype=DT, device=DEV) - d[:, :, None] * d[:, None, :]
        A = torch.zeros(n, 3, 3, dtype=DT, device=DEV).index_add_(0, pt, M) + 1e-9 * torch.eye(3, dtype=DT, device=DEV)
        b = torch.zeros(n, 3, dtype=DT, device=DEV).index_add_(0, pt, (M @ p[img][..., None])[..., 0])
        X = torch.linalg.solve(A, b)
    for _ in range(iters):
        r, z, _, JX = reproject(R[img], p[img], om[img], vel[img], K[img], rho, X[pt], uv, True)
        e = r.norm(dim=-1)
        w = torch.where((e < 2) & (z > 0.05), 1.0, 2 / e.clamp(min=1e-9)) * torch.isfinite(e) * (z > 0.05)
        r, JX = torch.nan_to_num(r), torch.nan_to_num(JX)
        A = torch.zeros(n, 3, 3, dtype=DT, device=DEV).index_add_(0, pt, (w[:, None, None] * JX).transpose(1, 2) @ JX)
        g = torch.zeros(n, 3, dtype=DT, device=DEV).index_add_(0, pt, ((w[:, None, None] * JX).transpose(1, 2) @ r[..., None])[..., 0])
        A = A + torch.diag_embed(1e-4 * torch.diagonal(A, dim1=1, dim2=2) + 1e-6)
        X = X - torch.linalg.solve(A, g).clamp(-0.5, 0.5)
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ba", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tracks", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_ba/colmap/tracks.npz")
    ap.add_argument("--split", type=Path, default=ROOT / "experiments/static_scene/studies/preprocessing_benchmark/split_oic_5f_ais_seq1.json")
    ap.add_argument("--max-points", type=int, default=150000)
    ap.add_argument("--sig-rot-deg", type=float, default=0.1)
    ap.add_argument("--sig-t-mm", type=float, default=5.0)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--poses", type=Path, default=None, help="npz names, c2w: only score these poses on the validation tracks")
    ap.add_argument("--no-dataset", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    held = json.loads(a.split.read_text())["images"]
    ba = json.loads((a.ba / "ba_result.json").read_text())
    rho = ba.get("quest_readout_ms", 0.0)
    cams, images = read_dataset(a.ba / "dataset")
    q = [im for im in images if stream_of(im["name"]) != "gopro"]
    tr = load_tracks(a.tracks)
    names = [str(n) for n in tr["image_names"]]
    train = [im for im in q if im["name"] not in held]
    if a.poses:
        z = np.load(a.poses)
        new = dict(zip(z["names"].astype(str), z["c2w"]))
        train = [im for im in train if im["name"] in new]
    ix = {im["name"]: i for i, im in enumerate(train)}
    look = np.array([ix.get(n, -1) for n in names])
    img, uv, pt = look[tr["obs_img"]], tr["obs_uv"], tr["obs_pt"]
    m = img >= 0
    img, uv, pt = img[m], uv[m], pt[m]
    cnt = np.bincount(pt, minlength=len(tr["points"]))
    cand = np.where((cnt >= 3) & (cnt <= 200))[0]
    np.random.default_rng(0).shuffle(cand)
    cand = cand[:a.max_points]
    remap = -np.ones(len(cnt), np.int64)
    remap[cand] = np.arange(len(cand))
    m = remap[pt] >= 0
    img, uv, pt = T(img[m], torch.long), T(uv[m]), T(remap[pt[m]], torch.long)
    n = len(cand)
    val = torch.arange(n, device=DEV) % 10 == 0
    st = np.array([0 if stream_of(im["name"]) == "left" else 1 for im in train])
    off = np.array([ba["time_offsets_ms"]["left"], ba["time_offsets_ms"]["right"]])
    t = np.array([slot_ts(im["name"]) for im in train], float) + off[st]
    om, vel = map(T, velocities(np.load(a.ba / "traj_refined.npz"), t, st, np.array(ba["T_quest_left_from_right"])))
    c2w = T(np.stack([im["c2w"] for im in train]))
    R0, p0 = c2w[:, :3, :3], c2w[:, :3, 3]
    K = T(np.stack([[*cams[im["cam"]]["K"][[0, 1, 0, 1], [0, 1, 2, 2]], cams[im["cam"]]["h"]] for im in train]))

    def evaluate(R, p, tag):
        s = val[pt]
        ids, inv = torch.unique(pt[s], return_inverse=True)
        X = triangulate(R, p, om, vel, K, rho, uv[s], img[s], inv, len(ids))
        e = reproject(R[img[s]], p[img[s]], om[img[s]], vel[img[s]], K[img[s]], rho, X[inv], uv[s])[0].norm(dim=-1).nan_to_num(1e3)
        out = {k: float(torch.quantile(e[:8_000_000], v)) for k, v in (("p50", .5), ("p75", .75), ("p90", .9))}
        print(f"{tag}: validation tracks ({len(ids)} points, {len(e)} obs) " + " ".join(f"{k} {v:.3f}" for k, v in out.items()) + " px", flush=True)
        return out, e

    rep = dict(readout_ms=rho, before=evaluate(R0, p0, "before")[0])
    if a.poses:
        P = T(np.stack([new[im["name"]] for im in train]))
        rep["after"] = evaluate(P[:, :3, :3], P[:, :3, 3], str(a.poses))[0]
        (a.out / "score.json").write_text(json.dumps(rep, indent=1))
        return
    s = ~val[pt]
    img_, uv_, pt_ = img[s], uv[s], pt[s]
    X = triangulate(R0, p0, om, vel, K, rho, uv_, img_, pt_, n)
    R, p, N = R0.clone(), p0.clone(), len(train)
    wr, wt = 1 / np.radians(a.sig_rot_deg) ** 2, 1 / (a.sig_t_mm / 1000) ** 2
    t0 = time.time()
    for it in range(a.iters):
        thr = 8.0 if it == 0 else 4.0
        r, z, Jc, JX = reproject(R[img_], p[img_], om[img_], vel[img_], K[img_], rho, X[pt_], uv_, True)
        e = r.norm(dim=-1)
        ok = torch.isfinite(e) & (e < thr) & (z > 0.05)
        c = torch.zeros(n, dtype=torch.long, device=DEV).index_add_(0, pt_, ok.long())
        ok &= c[pt_] >= 3
        o = ok.nonzero()[:, 0]
        o = o[torch.argsort(pt_[o])]
        ii, pp, r, Jc, JX, e = img_[o], pt_[o], r[o], Jc[o], JX[o], e[o]
        w = torch.where(e < 1, 1.0, 1 / e.clamp(min=1e-9))[:, None, None]
        S = torch.zeros(6 * N, 6 * N, dtype=DT, device=DEV)
        H = torch.zeros(N, 6, 6, dtype=DT, device=DEV).index_add_(0, ii, (w * Jc).transpose(1, 2) @ Jc)
        g = torch.zeros(N, 6, dtype=DT, device=DEV).index_add_(0, ii, ((w * Jc).transpose(1, 2) @ r[..., None])[..., 0])
        dev = torch.cat([T(Rotation.from_matrix((R @ R0.transpose(1, 2)).cpu().numpy()).as_rotvec()), p - p0], -1)
        W = T([wr] * 3 + [wt] * 3)
        H += torch.diag(W)
        g += W * dev
        C = torch.zeros(n, 3, 3, dtype=DT, device=DEV).index_add_(0, pp, (w * JX).transpose(1, 2) @ JX)
        C += torch.diag_embed(1e-6 * torch.diagonal(C, dim1=1, dim2=2) + 1e-6)
        gp = torch.zeros(n, 3, dtype=DT, device=DEV).index_add_(0, pp, ((w * JX).transpose(1, 2) @ r[..., None])[..., 0])
        Ci = torch.linalg.inv(C)
        B = (w * Jc).transpose(1, 2) @ JX                       # obs, 6, 3
        BC = B @ Ci[pp]
        g -= torch.zeros_like(g).index_add_(0, ii, (BC @ gp[pp][..., None])[..., 0])
        # S -= sum over pairs of observations of the same point
        cnt_ = torch.bincount(pp, minlength=n)
        first = torch.cat([torch.zeros(1, dtype=torch.long, device=DEV), cnt_.cumsum(0)])[:-1]
        S4 = S.view(N, 6, N, 6)
        reps = cnt_[pp]
        cum = torch.cat([torch.zeros(1, dtype=torch.long, device=DEV), reps.cumsum(0)])
        lo = 0
        while lo < len(pp):
            hi = max(lo + 1, int(torch.searchsorted(cum, cum[lo] + 3_000_000)) - 1)
            hi = min(hi, len(pp))
            q1 = torch.repeat_interleave(torch.arange(lo, hi, device=DEV), reps[lo:hi])
            q2 = first[pp[q1]] + (torch.arange(len(q1), device=DEV) - (cum[q1] - cum[lo]))
            blk = BC[q1] @ B[q2].transpose(1, 2)
            flat = (6 * ii[q1][:, None, None] + torch.arange(6, device=DEV)[None, :, None]) * (6 * N) + 6 * ii[q2][:, None, None] + torch.arange(6, device=DEV)[None, None]
            S.view(-1).index_add_(0, flat.reshape(-1), -blk.reshape(-1))
            lo = hi
        k = torch.arange(N, device=DEV)
        S4[k, :, k, :] += H
        dc = -torch.cholesky_solve(g.reshape(-1, 1), torch.linalg.cholesky(S)).reshape(N, 6)
        del S, S4
        BtD = torch.zeros(n, 3, dtype=DT, device=DEV).index_add_(0, pp, (B.transpose(1, 2) @ dc[ii][..., None])[..., 0])
        X = X - (Ci @ (gp + BtD)[..., None])[..., 0]
        R = T(Rotation.from_rotvec(dc[:, :3].cpu().numpy()).as_matrix()) @ R
        p = p + dc[:, 3:]
        print(f"it {it}: {len(o)} obs, before-step median {float(e.median()):.3f} px, step {np.degrees(float(dc[:, :3].norm(dim=-1).median())):.4f} deg "
              f"{1000 * float(dc[:, 3:].norm(dim=-1).median()):.2f} mm ({time.time() - t0:.0f} s)", flush=True)
    rep["after"] = evaluate(R, p, "after")[0]
    R, p = R.cpu().numpy(), p.cpu().numpy()
    dR = Rotation.from_matrix(R @ R0.cpu().numpy().transpose(0, 2, 1)).as_rotvec()
    dp = p - p0.cpu().numpy()
    rep["change"] = dict(rot_deg_median=float(np.degrees(np.median(np.linalg.norm(dR, axis=1)))), t_mm_median=float(1000 * np.median(np.linalg.norm(dp, axis=1))),
                         rot_deg_p90=float(np.degrees(np.percentile(np.linalg.norm(dR, axis=1), 90))), t_mm_p90=float(1000 * np.percentile(np.linalg.norm(dp, axis=1), 90)))
    print(json.dumps(rep["change"]))
    (a.out / "free_pose.json").write_text(json.dumps(rep, indent=1))
    out = {im["name"]: im["c2w"].copy() for im in q}
    for k in (0, 1):
        s = np.where(st == k)[0]
        s = s[np.argsort(t[s])]
        for im in q:
            if (stream_of(im["name"]) == "right") != bool(k):
                continue
            ti = slot_ts(im["name"]) + off[k]
            w = np.array([np.interp(ti, t[s], np.c_[dR, dp][s, c]) for c in range(6)])  # exact at training images
            out[im["name"]][:3, :3] = Rotation.from_rotvec(w[:3]).as_matrix() @ out[im["name"]][:3, :3]
            out[im["name"]][:3, 3] += w[3:]
    np.savez(a.out / "poses.npz", names=np.array(list(out)), c2w=np.stack(list(out.values())))


if __name__ == "__main__":
    main()
