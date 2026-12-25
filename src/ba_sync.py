#!/usr/bin/env python3
"""Continuous-time bundle adjustment of Quest + GoPro poses, extrinsics and time synchronisation.

Every image (Quest-left, Quest-right, GoPro) is posed from the dense Quest tracking trajectory (50 Hz headset poses,
export_quest_traj.py) at that image's own capture time, so poses, extrinsics and clocks are refined together:

    tau            = t_image + d_stream                                   (ms; Quest-left / right / GoPro offsets)
                     + [GoPro] r * (t_image - t_mid) + rho * (v - cy) / H  (clock drift, rolling-shutter readout)
    c2w(tau)       = Corr(tau) * TrackLeft(tau) * X_stream                (OpenCV axes, world = prepared dataset)
    Corr(tau)      = world-frame SE(3) correction, linear between knots every --knot-dt s (tracking drift)
    X_left = I,  X_right = T_LR0 * Exp(eta_R),  X_gopro = T_LG0 * Exp(eta_G)

Observations come from either front-end (frontend_colmap.py or frontend_vggt.py: see ba_common.py). The solver is
Levenberg-Marquardt with a dense Schur complement over the non-point parameters (GPU, float64), a Huber loss on
reprojection error and Gaussian priors that keep the gauge (knot corrections), the extrinsics and the clocks near
their calibrated values. Outliers are removed between rounds.

Writes to --out: ba_result.json (offsets, drift, readout, extrinsics, residual stats) and dataset/ (RaDe-GS
COLMAP model: refined images.txt for every image of --dataset, images and points3D.ply linked to the source).

  python src/ba_sync.py --dataset data/processed/X_radegs --traj data/processed/X_ba/quest_traj.npz \
      --recording data/input/.../seq1 --tracks data/processed/X_ba/colmap/tracks.npz --out data/processed/X_ba/colmap_ba
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ba_common import ROOT, gopro_raw_times_ms, load_tracks, read_dataset, slot_ts, stream_of, write_images_txt

torch.backends.cuda.matmul.allow_tf32 = False
DEV = torch.device("cuda")
DT = torch.float64
S_IDX = {"left": 0, "right": 1, "gopro": 2}
NLOC = 24  # local parameter slots per observation (see residual())


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--traj", type=Path, required=True)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--tracks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extrinsic", type=Path, default=ROOT / "config" / "extrinsic_ba.json")
    ap.add_argument("--init-gopro-offset-ms", type=float, default=100.0)
    ap.add_argument("--knot-dt", type=float, default=0.5, help="tracking-correction knot spacing (s)")
    ap.add_argument("--max-points", type=int, default=200000)
    ap.add_argument("--min-track", type=int, default=3)
    ap.add_argument("--huber-px", type=float, default=2.0)
    ap.add_argument("--reject-px", type=float, nargs="+", default=[12.0, 6.0, 4.0],
                    help="outlier threshold per round (the number of values = number of rounds)")
    ap.add_argument("--iters", type=int, default=25, help="LM iterations per round")
    ap.add_argument("--no-rolling-shutter", action="store_true")
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--refine-gopro-focal", action="store_true")
    ap.add_argument("--fix", nargs="*", default=[], choices=["gopro_ext_t", "gopro_ext_r", "right_ext", "knots", "time"],
                    help="hold parameter groups at their initial value")
    ap.add_argument("--refine-gopro-distortion", action="store_true",
                    help="residual radial distortion k1, k2 of the (already undistorted) GoPro images; GoPro images are re-undistorted")
    # prior sigmas
    ap.add_argument("--sig-knot-rot-deg", type=float, default=2.0)
    ap.add_argument("--sig-knot-t-m", type=float, default=0.2)
    ap.add_argument("--sig-smooth-rot-deg", type=float, default=0.3, help="per knot step")
    ap.add_argument("--sig-smooth-t-m", type=float, default=0.01, help="per knot step")
    ap.add_argument("--sig-ext-rot-deg", type=float, default=2.0)
    ap.add_argument("--sig-ext-t-m", type=float, default=0.02)
    ap.add_argument("--sig-quest-dt-ms", type=float, default=50.0)
    ap.add_argument("--sig-gopro-dt-ms", type=float, default=1000.0)
    ap.add_argument("--sig-drift-ppm", type=float, default=1000.0)
    ap.add_argument("--sig-readout-ms", type=float, default=50.0)
    ap.add_argument("--sig-focal", type=float, default=0.2)
    ap.add_argument("--sig-dist", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    # preprocessing pipeline / benchmark (all off by default)
    ap.add_argument("--frame-times", type=Path, default=None,
                    help="preprocess/audit.py timing.json: use the corrected capture time of repeated GoPro frames")
    ap.add_argument("--time-overrides", type=Path, default=None, help="json {image name: time ms}, replaces the base time")
    ap.add_argument("--holdout", type=Path, default=None,
                    help="split json with images {name: label}: excluded from the fit, their pose is predicted and "
                         "their reprojection errors are written to holdout_obs.npz")
    ap.add_argument("--drop-streams", nargs="*", default=[], choices=["right", "gopro"], help="ignore these observations")
    ap.add_argument("--time-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="only use observations in this fraction of the recording, e.g. 0 0.5")
    ap.add_argument("--refine-quest-readout", action="store_true", help="solve a rolling-shutter readout shared by both Quest cameras")
    ap.add_argument("--refine-quest-lens", action="store_true", help="solve focal scale, k1, k2 of each Quest camera")
    ap.add_argument("--no-dataset", action="store_true", help="stop after ba_result.json")
    return ap.parse_args()


# ----------------------------------------------------------------------------- Lie helpers (torch, batched)
def skew(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                        torch.stack([w[..., 2], z, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def so3_exp(w):
    th2 = (w * w).sum(-1)[..., None, None]
    small = th2 < 1e-10
    th2s = torch.where(small, torch.ones_like(th2), th2)
    th = torch.sqrt(th2s)
    A = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    B = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / th2s)
    K = skew(w)
    I = torch.eye(3, dtype=w.dtype, device=w.device).expand(K.shape)
    return I + A * K + B * (K @ K)


# ----------------------------------------------------------------------------- the model
class Model:
    """Parameter layout: [knots (nk*6) | eta_R (6) | eta_G (6) | d_L d_R d_G (3) | drift r | readout rho | focal | k1 | k2
    | Quest readout | left focal k1 k2 | right focal k1 k2]"""

    def __init__(self, a, traj, T_LR0, T_LG0, t_lo, t_hi, t_mid):
        self.a = a
        self.knot_dt = 1000.0 * a.knot_dt
        self.k0 = t_lo - 1.0
        self.nk = int(math.ceil((t_hi + 1.0 - self.k0) / self.knot_dt)) + 1
        nk6 = 6 * self.nk
        self.o_eta = {1: nk6, 2: nk6 + 6}
        self.o_d = nk6 + 12
        self.o_r, self.o_rho, self.o_f, self.o_k = nk6 + 15, nk6 + 16, nk6 + 17, nk6 + 18
        self.o_q = nk6 + 20
        self.n = nk6 + 27
        self.t_mid = t_mid
        # dense trajectory
        ts = traj["t_ms"]
        c2w = traj["c2w_left"]
        R = c2w[:, :3, :3]
        om = Rotation.from_matrix(np.einsum("nji,njk->nik", R[:-1], R[1:])).as_rotvec()
        self.tr_t = torch.tensor(ts, dtype=DT, device=DEV)
        self.tr_R = torch.tensor(R, dtype=DT, device=DEV)
        self.tr_p = torch.tensor(c2w[:, :3, 3], dtype=DT, device=DEV)
        self.tr_om = torch.tensor(np.concatenate([om, om[-1:]]), dtype=DT, device=DEV)
        X0 = np.stack([np.eye(4), T_LR0, T_LG0])
        self.X0 = torch.tensor(X0, dtype=DT, device=DEV)
        # which parameters are active (others are held at their value)
        self.active = torch.ones(self.n, dtype=torch.bool, device=DEV)
        if a.no_drift:
            self.active[self.o_r] = False
        if a.no_rolling_shutter:
            self.active[self.o_rho] = False
        if not a.refine_gopro_focal:
            self.active[self.o_f] = False
        if not a.refine_gopro_distortion:
            self.active[self.o_k:self.o_k + 2] = False
        self.active[self.o_q] = getattr(a, "refine_quest_readout", False)
        self.active[self.o_q + 1:self.o_q + 7] = getattr(a, "refine_quest_lens", False)
        fix = set(a.fix)
        if "gopro_ext_t" in fix:
            self.active[self.o_eta[2] + 3:self.o_eta[2] + 6] = False
        if "gopro_ext_r" in fix:
            self.active[self.o_eta[2]:self.o_eta[2] + 3] = False
        if "right_ext" in fix:
            self.active[self.o_eta[1]:self.o_eta[1] + 6] = False
        if "knots" in fix:
            self.active[:nk6] = False
        if "time" in fix:
            self.active[self.o_d:self.o_d + 3] = False

    def init_params(self, gopro_offset_ms):
        th = torch.zeros(self.n, dtype=DT, device=DEV)
        th[self.o_d + 2] = gopro_offset_ms
        return th

    # --- time and indices (no gradient) ----------------------------------------------------------
    def tau(self, th, ob):
        t = ob["t"] + th[self.o_d + ob["s"]]
        g = ob["s"] == 2
        t = t + g * (th[self.o_r] * 1e-6 * (ob["t"] - self.t_mid) + th[self.o_rho] * (ob["uv"][:, 1] - ob["cy"]) / ob["H"])
        t = t + ~g * th[self.o_q] * (ob["uv"][:, 1] - ob["cy"]) / ob["H"]
        return t

    def local_index(self, th, ob):
        """(K, NLOC) parameter indices for every observation (-1 = unused slot), plus segment / knot indices."""
        tau = self.tau(th, ob)
        j = torch.clamp(torch.searchsorted(self.tr_t, tau) - 1, 0, len(self.tr_t) - 2)
        k = torch.clamp(torch.floor((tau - self.k0) / self.knot_dt).long(), 0, self.nk - 2)
        K = len(tau)
        idx = torch.full((K, NLOC), -1, dtype=torch.long, device=DEV)
        ar6 = torch.arange(6, device=DEV)
        idx[:, 0:6] = 6 * k[:, None] + ar6
        idx[:, 6:12] = 6 * (k[:, None] + 1) + ar6
        s = ob["s"]
        for sid in (1, 2):
            m = s == sid
            idx[m, 12:18] = self.o_eta[sid] + ar6
        idx[:, 18] = self.o_d + s
        g = s == 2
        idx[g, 19] = self.o_r
        idx[g, 20] = self.o_rho
        idx[g, 21] = self.o_f
        idx[g, 22] = self.o_k
        idx[g, 23] = self.o_k + 1
        idx[~g, 20] = self.o_q
        for sid in (0, 1):
            for q in range(3):
                idx[s == sid, 21 + q] = self.o_q + 1 + 3 * sid + q
        inactive = ~self.active[idx.clamp(min=0)]
        idx[inactive] = -1
        return idx, j, k

    def gather(self, th, idx):
        return torch.where(idx >= 0, th[idx.clamp(min=0)], torch.zeros((), dtype=DT, device=DEV))

    # --- residual for one batch of observations; differentiable in (loc, X) ---------------------------
    def residual(self, loc, X, c):
        """loc (K,24): [xi_k(6), xi_k+1(6), eta(6), d, r, rho, focal, k1, k2]; X (K,3) world point."""
        g = c["g"]
        # unused slots are zero, so the Quest cameras keep a global-shutter pinhole model unless --refine-quest-* is given
        tau = c["t"] + loc[:, 18] + g * loc[:, 19] * 1e-6 * (c["t"] - self.t_mid) + loc[:, 20] * c["row"]
        # dense trajectory
        al = ((tau - c["tj"]) / c["dtj"])[:, None]
        RL = c["Rj"] @ so3_exp(al * c["omj"])
        pL = c["pj"] + al * c["dpj"]
        # tracking correction
        be = ((tau - c["kt"]) / self.knot_dt)[:, None]
        xi = (1 - be) * loc[:, 0:6] + be * loc[:, 6:12]
        RE = so3_exp(xi[:, :3])
        Rc = RE @ RL
        pc = (RE @ pL[..., None])[..., 0] + xi[:, 3:]
        # stream extrinsic
        Rx = c["R0"] @ so3_exp(loc[:, 12:15])
        tx = c["t0"] + (c["R0"] @ loc[:, 15:18, None])[..., 0]
        R = Rc @ Rx
        p = (Rc @ tx[..., None])[..., 0] + pc
        Xc = (R.transpose(-1, -2) @ (X - p)[..., None])[..., 0]
        fs = 1 + loc[:, 21]
        z = Xc[:, 2]
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
        r2 = x * x + y * y
        dfac = 1 + loc[:, 22] * r2 + loc[:, 23] * r2 * r2
        u = c["fx"] * fs * x * dfac + c["cx"]
        v = c["fy"] * fs * y * dfac + c["cy"]
        return torch.stack([u, v], -1) - c["uv"]

    def consts(self, ob, j, k):
        jj = j
        return dict(
            g=(ob["s"] == 2).to(DT), t=ob["t"], row=(ob["uv"][:, 1] - ob["cy"]) / ob["H"],
            tj=self.tr_t[jj], dtj=self.tr_t[jj + 1] - self.tr_t[jj], Rj=self.tr_R[jj], omj=self.tr_om[jj],
            pj=self.tr_p[jj], dpj=self.tr_p[jj + 1] - self.tr_p[jj],
            kt=self.k0 + k.to(DT) * self.knot_dt,
            R0=self.X0[ob["s"], :3, :3], t0=self.X0[ob["s"], :3, 3],
            fx=ob.get("fx"), fy=ob.get("fy"), cx=ob.get("cx"), cy=ob["cy"], uv=ob["uv"])

    def poses(self, th, t, s, row=None):
        """c2w (N,4,4) at base times t (ms) for streams s; row = (v-cy)/H for rolling shutter (default centre)."""
        ob = dict(t=t, s=s, uv=torch.zeros(len(t), 2, dtype=DT, device=DEV), cy=torch.zeros(len(t), dtype=DT, device=DEV),
                  H=torch.ones(len(t), dtype=DT, device=DEV))
        idx, j, k = self.local_index(th, ob)
        loc = self.gather(th, idx)
        c = self.consts(ob, j, k)
        g = c["g"]
        tau = c["t"] + loc[:, 18] + g * loc[:, 19] * 1e-6 * (c["t"] - self.t_mid)
        al = ((tau - c["tj"]) / c["dtj"])[:, None]
        RL = c["Rj"] @ so3_exp(al * c["omj"])
        pL = c["pj"] + al * c["dpj"]
        be = ((tau - c["kt"]) / self.knot_dt)[:, None]
        xi = (1 - be) * loc[:, 0:6] + be * loc[:, 6:12]
        RE = so3_exp(xi[:, :3])
        Rc, pc = RE @ RL, (RE @ pL[..., None])[..., 0] + xi[:, 3:]
        Rx = c["R0"] @ so3_exp(loc[:, 12:15])
        tx = c["t0"] + (c["R0"] @ loc[:, 15:18, None])[..., 0]
        out = torch.eye(4, dtype=DT, device=DEV).repeat(len(t), 1, 1)
        out[:, :3, :3] = Rc @ Rx
        out[:, :3, 3] = (Rc @ tx[..., None])[..., 0] + pc
        return out

    # --- priors: linear residuals  (A th - b) / sigma ------------------------------------------------
    def prior_terms(self, th0_gopro_ms):
        a = self.a
        rows, b, w = [], [], []

        def add(coefs, target, sigma):
            rows.append(coefs)
            b.append(target)
            w.append(1.0 / sigma ** 2)

        rr, rt = math.radians(a.sig_knot_rot_deg), a.sig_knot_t_m
        sr, stt = math.radians(a.sig_smooth_rot_deg), a.sig_smooth_t_m
        for kk in range(self.nk):
            for d in range(6):
                add({6 * kk + d: 1.0}, 0.0, rr if d < 3 else rt)
                if kk + 1 < self.nk:
                    add({6 * (kk + 1) + d: 1.0, 6 * kk + d: -1.0}, 0.0, sr if d < 3 else stt)
        for sid in (1, 2):
            for d in range(6):
                add({self.o_eta[sid] + d: 1.0}, 0.0, math.radians(a.sig_ext_rot_deg) if d < 3 else a.sig_ext_t_m)
        add({self.o_d: 1.0}, 0.0, a.sig_quest_dt_ms)
        add({self.o_d + 1: 1.0}, 0.0, a.sig_quest_dt_ms)
        add({self.o_d + 2: 1.0}, th0_gopro_ms, a.sig_gopro_dt_ms)
        add({self.o_r: 1.0}, 0.0, a.sig_drift_ppm)
        add({self.o_rho: 1.0}, 0.0, a.sig_readout_ms)
        add({self.o_f: 1.0}, 0.0, a.sig_focal)
        add({self.o_k: 1.0}, 0.0, a.sig_dist)
        add({self.o_k + 1: 1.0}, 0.0, a.sig_dist)
        for q, sig in enumerate((a.sig_readout_ms, *2 * (a.sig_focal, a.sig_dist, a.sig_dist))):
            add({self.o_q + q: 1.0}, 0.0, sig)
        P = torch.zeros(len(rows), self.n, dtype=DT, device=DEV)
        for i, r in enumerate(rows):
            for col, v in r.items():
                P[i, col] = v
        return P, torch.tensor(b, dtype=DT, device=DEV), torch.tensor(w, dtype=DT, device=DEV)


# ----------------------------------------------------------------------------- the solver
class Problem:
    def __init__(self, model, ob, X, pt, th0_gopro_ms, huber):
        self.m, self.ob, self.pt, self.huber = model, ob, pt, huber
        self.P, self.pb, self.pw = model.prior_terms(th0_gopro_ms)
        self.np_ = X.shape[0]
        self.order = torch.argsort(pt)  # observations grouped by point (for Schur chunks)
        self.chunk = 1 << 18

    def obs_slices(self):
        K = len(self.pt)
        for s in range(0, K, self.chunk):
            yield slice(s, min(K, s + self.chunk))

    def sub(self, ob, sl):
        return {k: v[sl] for k, v in ob.items()}

    def residuals(self, th, X):
        out = []
        for sl in self.obs_slices():
            o = self.sub(self.ob, sl)
            idx, j, k = self.m.local_index(th, o)
            loc = self.m.gather(th, idx)
            out.append(self.m.residual(loc, X[self.pt[sl]], self.m.consts(o, j, k)))
        return torch.cat(out)

    def robust(self, e):
        h = self.huber
        cost = torch.where(e < h, e * e, 2 * h * e - h * h)
        w = torch.where(e < h, torch.ones_like(e), h / e.clamp(min=1e-12))
        return cost, w

    def cost(self, th, X):
        e = self.residuals(th, X).norm(dim=-1)
        c, _ = self.robust(e)
        pr = self.P @ th - self.pb
        return c.sum() + (self.pw * pr * pr).sum()

    def linearize(self, th, X):
        """Per-observation Jacobians, weights and residuals."""
        n = self.m.n
        A = torch.zeros((n + 1) * (n + 1), dtype=DT, device=DEV)  # +1 dummy row/col for unused slots
        gc = torch.zeros(n + 1, dtype=DT, device=DEV)
        C = torch.zeros(self.np_, 3, 3, dtype=DT, device=DEV)
        gp = torch.zeros(self.np_, 3, dtype=DT, device=DEV)
        Bs, idxs = [], []
        cost = torch.zeros((), dtype=DT, device=DEV)

        for sl in self.obs_slices():
            o = self.sub(self.ob, sl)
            idx, j, k = self.m.local_index(th, o)
            loc = self.m.gather(th, idx)
            Xo = X[self.pt[sl]]
            c = self.m.consts(o, j, k)

            def f(l, x):
                return self.m.residual(l, x, c)

            r = f(loc, Xo)
            # forward-mode Jacobians: one tangent per local slot / point coordinate
            Jl = torch.stack([torch.func.jvp(f, (loc, Xo), (torch.zeros_like(loc).index_fill_(1, torch.tensor([q], device=DEV), 1.0),
                                                            torch.zeros_like(Xo)))[1] for q in range(NLOC)], -1)  # K,2,22
            Jx = torch.stack([torch.func.jvp(f, (loc, Xo), (torch.zeros_like(loc),
                                                            torch.zeros_like(Xo).index_fill_(1, torch.tensor([q], device=DEV), 1.0)))[1] for q in range(3)], -1)  # K,2,3
            e = r.norm(dim=-1)
            cst, w = self.robust(e)
            cost = cost + cst.sum()
            Jl = Jl * (idx >= 0)[:, None, :]
            ii = torch.where(idx >= 0, idx, torch.full_like(idx, n))
            wJl = w[:, None, None] * Jl
            M = wJl.transpose(1, 2) @ Jl                       # K,22,22
            flat = ii[:, :, None] * (n + 1) + ii[:, None, :]
            A.index_add_(0, flat.reshape(-1), M.reshape(-1))
            gc.index_add_(0, ii.reshape(-1), (wJl.transpose(1, 2) @ r[..., None])[..., 0].reshape(-1))
            ptk = self.pt[sl]
            C.index_add_(0, ptk, (w[:, None, None] * Jx).transpose(1, 2) @ Jx)
            gp.index_add_(0, ptk, ((w[:, None, None] * Jx).transpose(1, 2) @ r[..., None])[..., 0])
            Bs.append(wJl.transpose(1, 2) @ Jx)                # K,22,3
            idxs.append(ii)
        A = A.view(n + 1, n + 1)[:n, :n]
        gc = gc[:n]
        # priors
        pr = self.P @ th - self.pb
        A = A + self.P.T @ (self.pw[:, None] * self.P)
        gc = gc + self.P.T @ (self.pw * pr)
        cost = cost + (self.pw * pr * pr).sum()
        return dict(A=A, gc=gc, C=C, gp=gp, B=torch.cat(Bs), ii=torch.cat(idxs), cost=cost)

    def solve(self, L, lam):
        n = self.m.n
        act = self.m.active
        A = L["A"].clone()
        dA = torch.diagonal(A)
        A += torch.diag(lam * dA.clamp(min=1e-9))
        C = L["C"].clone()
        dC = torch.diagonal(C, dim1=1, dim2=2)
        C += torch.diag_embed(lam * dC.clamp(min=1e-9) + 1e-9)
        Lc = torch.linalg.cholesky(C)                                   # P,3,3
        Ci = torch.cholesky_inverse(Lc)
        S = A
        rhs = -L["gc"].clone()
        # Schur complement, chunked over points: S -= B C^-1 B^T, rhs += B C^-1 g_p
        order = self.order
        pt_sorted = self.pt[order]
        bounds = torch.searchsorted(pt_sorted, torch.arange(0, self.np_ + 1, 20000, device=DEV))
        bounds = torch.cat([bounds, torch.tensor([len(order)], device=DEV)]).unique()
        Ci_g = (Ci @ L["gp"][..., None])[..., 0]
        for a0, a1 in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            o = order[a0:a1]
            p0 = int(pt_sorted[a0])
            p1 = int(pt_sorted[a1 - 1]) + 1
            npc = p1 - p0
            F = torch.zeros(n + 1, npc, 3, dtype=DT, device=DEV)
            pl = self.pt[o] - p0
            # scatter B (K,22,3) into F[param, point, :]
            F.index_put_((L["ii"][o].reshape(-1), pl.repeat_interleave(NLOC)), L["B"][o].reshape(-1, 3), accumulate=True)
            F = F[:n]
            G = torch.einsum("npc,pcd->npd", F, Ci[p0:p1])               # B C^-1
            S -= G.reshape(n, -1) @ F.reshape(n, -1).T
            rhs += torch.einsum("npc,pc->n", F, Ci_g[p0:p1])
        # inactive parameters are held fixed
        S[~act] = 0
        S[:, ~act] = 0
        S[~act, ~act] = 1
        rhs[~act] = 0
        dth = torch.linalg.solve(S, rhs)
        # back-substitute points: dX = C^-1 (-g_p - B^T dth)
        BtD = torch.zeros(self.np_, 3, dtype=DT, device=DEV)
        dth1 = torch.cat([dth, torch.zeros(1, dtype=DT, device=DEV)])
        BtD.index_add_(0, self.pt, (L["B"].transpose(1, 2) @ dth1[L["ii"]][..., None])[..., 0])
        dX = -(Ci @ (L["gp"] + BtD)[..., None])[..., 0]
        return dth, dX

    def run(self, th, X, iters, log):
        lam = 1e-4
        L = self.linearize(th, X)
        for it in range(iters):
            dth, dX = self.solve(L, lam)
            th_n, X_n = th + dth, X + dX
            c_n = self.cost(th_n, X_n)
            if torch.isfinite(c_n) and c_n < L["cost"]:
                rel = float((L["cost"] - c_n) / L["cost"])
                th, X = th_n, X_n
                lam = max(lam / 3, 1e-8)
                L = self.linearize(th, X)
                log(f"    it {it:2d} cost {float(L['cost']):.6e} (-{100 * rel:.3f}%) lam {lam:.1e}  " + self.m_summary(th))
                if rel < 1e-6:
                    break
            else:
                lam *= 5
                if lam > 1e6:
                    break
        return th, X

    def m_summary(self, th):
        m = self.m
        return (f"dL {float(th[m.o_d]):+.1f} dR {float(th[m.o_d + 1]):+.1f} dG {float(th[m.o_d + 2]):+.1f} ms, "
                f"drift {float(th[m.o_r]):+.1f} ppm, readout {float(th[m.o_rho]):+.1f} ms")


# ----------------------------------------------------------------------------- driver
def triangulate(model, th, ob, pt, n_pts):
    """Linear (DLT-style midpoint least squares) re-triangulation of every point from the current poses."""
    t = model.tau(th, ob)
    c2w = model.poses(th, ob["t"], ob["s"])  # centre-row poses are fine for initialisation
    R, p = c2w[:, :3, :3], c2w[:, :3, 3]
    x = (ob["uv"][:, 0] - ob["cx"]) / ob["fx"]
    y = (ob["uv"][:, 1] - ob["cy"]) / ob["fy"]
    d = (R @ torch.stack([x, y, torch.ones_like(x)], -1)[..., None])[..., 0]
    d = d / d.norm(dim=-1, keepdim=True)
    Pm = torch.eye(3, dtype=DT, device=DEV) - d[:, :, None] * d[:, None, :]
    A = torch.zeros(n_pts, 3, 3, dtype=DT, device=DEV).index_add_(0, pt, Pm)
    b = torch.zeros(n_pts, 3, dtype=DT, device=DEV).index_add_(0, pt, (Pm @ p[..., None])[..., 0])
    del t
    return torch.linalg.solve(A + 1e-9 * torch.eye(3, dtype=DT, device=DEV), b)


def umeyama(A, B):
    """Similarity (s, R, t) with B ~ s R A + t."""
    ma, mb = A.mean(0), B.mean(0)
    H = (A - ma).T @ (B - mb)
    U, S, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = float(np.trace(np.diag(S) @ D) / ((A - ma) ** 2).sum())
    return s, R, mb - s * R @ ma


def transform_ply(src, dst, s, R, t):
    from plyfile import PlyData
    ply = PlyData.read(str(src))
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    xyz = s * xyz @ R.T + t
    v["x"], v["y"], v["z"] = xyz.T.astype(v["x"].dtype)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    ply.write(str(dst))


def gopro_reundistort(src, ds, names, cam, fs, k1, k2):
    """Resample GoPro images into a pinhole camera given the residual model u = f*fs*x*(1+k1 r^2+k2 r^4) + c.
    Keeps the image size and the centred principal point, picks the widest focal with no invalid border."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor

    W, H = cam["w"], cam["h"]
    f0, cx, cy = cam["K"][0, 0], cam["K"][0, 2], cam["K"][1, 2]
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))

    def maps(fo):
        x, y = (uu - cx) / fo, (vv - cy) / fo
        r2 = x * x + y * y
        d = 1 + k1 * r2 + k2 * r2 * r2
        return (f0 * fs * x * d + cx).astype(np.float32), (f0 * fs * y * d + cy).astype(np.float32)

    def valid(fo):
        mx, my = maps(fo)
        b = [np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]) for m in (mx, my)]
        return b[0].min() >= 0 and b[0].max() <= W - 1 and b[1].min() >= 0 and b[1].max() <= H - 1

    lo, hi = 0.3 * f0 * fs, 3.0 * f0 * fs
    assert valid(hi) and not valid(lo)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if valid(mid) else (mid, hi)
    mx, my = maps(hi)
    (ds / "images").mkdir(parents=True, exist_ok=True)

    def job(n):
        out = ds / "images" / n
        if out.is_symlink():
            out.unlink()
        cv2.imwrite(str(out), cv2.remap(cv2.imread(str(src / "images" / n)), mx, my, cv2.INTER_LANCZOS4))

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(job, names))
    return hi


def stats(e, s):
    out = {}
    for name, sid in S_IDX.items():
        m = s == sid
        if m.any():
            x = e[m].cpu().numpy()
            out[name] = dict(n=int(m.sum()), p50=float(np.median(x)), p90=float(np.percentile(x, 90)),
                             rms=float(np.sqrt((x ** 2).mean())))
    return out


def fmt_stats(st):
    return "  ".join(f"{k}: p50 {v['p50']:.2f} p90 {v['p90']:.2f} px (n={v['n']})" for k, v in st.items())


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / "ba_log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    rng = np.random.default_rng(a.seed)
    cams, images = read_dataset(a.dataset)
    traj = dict(np.load(a.traj))
    T_LR0 = traj["T_left_right"]
    T_LG0 = np.asarray(json.loads(a.extrinsic.read_text())["T_quest_left_from_gopro"])
    g_times = gopro_raw_times_ms(a.recording)

    if a.frame_times:
        fixed = json.loads(a.frame_times.read_text())["frames"]
        g_times = {ts: fixed[str(ts)]["corrected_ms"] for ts in g_times}
    overrides = json.loads(a.time_overrides.read_text()) if a.time_overrides else {}
    held = json.loads(a.holdout.read_text())["images"] if a.holdout else {}

    def base_time(name):
        if name in overrides:
            return overrides[name]
        return g_times[slot_ts(name)] if stream_of(name) == "gopro" else float(slot_ts(name))

    tr = load_tracks(a.tracks)
    names = [str(n) for n in tr["image_names"]]
    im_by_name = {im["name"]: im for im in images}
    # per-image tables
    i_s = np.array([S_IDX[stream_of(n)] for n in names])
    i_t = np.array([base_time(n) for n in names])
    i_K = np.array([cams[im_by_name[n]["cam"]]["K"] for n in names])
    i_H = np.array([cams[im_by_name[n]["cam"]]["h"] for n in names], np.float64)

    # observations: keep points with >= min_track views, subsample points (all GoPro-observed points first)
    obs_img, obs_uv, obs_pt = tr["obs_img"], tr["obs_uv"], tr["obs_pt"]
    obs_id = np.arange(len(obs_img))
    use = ~np.isin(i_s, [S_IDX[s] for s in a.drop_streams])[obs_img]
    if a.time_range:
        lo, hi = np.quantile(i_t, [0, 1])
        f = (i_t - lo) / (hi - lo)
        use &= ((f >= a.time_range[0]) & (f <= a.time_range[1]))[obs_img]
    obs_img, obs_uv, obs_pt, obs_id = obs_img[use], obs_uv[use], obs_pt[use], obs_id[use]
    i_held = np.array([n in held for n in names])
    ho = i_held[obs_img]
    h_img, h_uv, h_pt, h_id = obs_img[ho], obs_uv[ho], obs_pt[ho], obs_id[ho]
    obs_img, obs_uv, obs_pt = obs_img[~ho], obs_uv[~ho], obs_pt[~ho]
    n_pts0 = len(tr["points"])
    cnt = np.bincount(obs_pt, minlength=n_pts0)
    has_g = np.zeros(n_pts0, bool)
    has_g[obs_pt[i_s[obs_img] == 2]] = True
    ok = cnt >= a.min_track
    cand_g, cand_q = np.where(ok & has_g)[0], np.where(ok & ~has_g)[0]
    rng.shuffle(cand_g)
    rng.shuffle(cand_q)
    # half the budget for GoPro-observed points (they carry the clock / extrinsic), the rest Quest-only
    n_g = min(len(cand_g), max(a.max_points // 2, a.max_points - len(cand_q)))
    keep_pts = np.concatenate([cand_g[:n_g], cand_q[: a.max_points - n_g]])
    remap = -np.ones(n_pts0, np.int64)
    remap[keep_pts] = np.arange(len(keep_pts))
    m = remap[obs_pt] >= 0
    obs_img, obs_uv, obs_pt = obs_img[m], obs_uv[m], remap[obs_pt[m]]
    log(f"[ba] {len(names)} images, {len(keep_pts)} points ({n_g} seen by GoPro), "
        f"{len(obs_img)} observations")

    def T(x, dt=DT):
        return torch.tensor(x, dtype=dt, device=DEV)

    def make_ob(oi, uv):
        return dict(t=T(i_t[oi]), s=T(i_s[oi], torch.long), uv=T(uv),
                    fx=T(i_K[oi, 0, 0]), fy=T(i_K[oi, 1, 1]), cx=T(i_K[oi, 0, 2]), cy=T(i_K[oi, 1, 2]), H=T(i_H[oi]))

    ob = make_ob(obs_img, obs_uv)
    pt = T(obs_pt, torch.long)
    img_of_obs = obs_img

    all_t = np.array([base_time(im["name"]) for im in images])
    t_lo = max(traj["t_ms"][0] + 1, all_t.min() - 2000)
    t_hi = min(traj["t_ms"][-1] - 1, all_t.max() + 2000)
    g_t = np.array([base_time(n) for n in names if stream_of(n) == "gopro"])
    t_mid = float(np.median(g_t)) if len(g_t) else float(np.median(all_t))
    model = Model(a, traj, T_LR0, T_LG0, t_lo, t_hi, t_mid)
    th = model.init_params(a.init_gopro_offset_ms)
    log(f"[ba] {model.nk} knots every {a.knot_dt} s, {model.n} non-point parameters "
        f"(active {int(model.active.sum())}), t_mid {t_mid:.0f}")

    # initial points: triangulated from the prior poses (front-end points are not trusted / may be absent)
    with torch.no_grad():
        X = triangulate(model, th, ob, pt, len(keep_pts))
        e0 = Problem(model, ob, X, pt, a.init_gopro_offset_ms, a.huber_px).residuals(th, X).norm(dim=-1)
    st0 = stats(e0, ob["s"])
    log(f"[ba] initial reprojection: {fmt_stats(st0)}")
    t0 = time.time()
    keep = torch.ones(len(pt), dtype=torch.bool, device=DEV)
    for rnd, thr in enumerate(a.reject_px):
        # re-triangulate from current poses (robust to bad initial points), then reject outliers
        with torch.no_grad():
            sel = keep.nonzero()[:, 0]
            obr = {k: v[sel] for k, v in ob.items()}
            # unique points still observed
            pts_used, ptr = torch.unique(pt[sel], return_inverse=True)
            Xr = X[pts_used]
            prob = Problem(model, obr, Xr, ptr, a.init_gopro_offset_ms, a.huber_px)
            e = prob.residuals(th, Xr).norm(dim=-1)
            good = e < thr
            # keep points with >= 2 good observations (and finite)
            gcount = torch.zeros(len(pts_used), device=DEV, dtype=torch.long).index_add_(0, ptr, good.long())
            good &= (gcount[ptr] >= 2) & torch.isfinite(e)
            sel = sel[good]
            keep = torch.zeros_like(keep)
            keep[sel] = True
            obr = {k: v[sel] for k, v in ob.items()}
            pts_used2, ptr = torch.unique(pt[sel], return_inverse=True)
            Xr = Xr[torch.searchsorted(pts_used, pts_used2)]
        log(f"[ba] round {rnd + 1}/{len(a.reject_px)}: reject > {thr} px -> {len(sel)} obs, {len(pts_used2)} points")
        prob = Problem(model, obr, Xr, ptr, a.init_gopro_offset_ms, a.huber_px)
        th, Xr = prob.run(th, Xr, a.iters, log)
        X = X.clone()
        X[pts_used2] = Xr
        with torch.no_grad():
            e = prob.residuals(th, Xr).norm(dim=-1)
        log(f"[ba]   residuals: {fmt_stats(stats(e, obr['s']))}  ({time.time() - t0:.0f} s)")

    st1 = stats(e, obr["s"])
    st_h = None
    if held:
        alive = np.zeros(len(keep_pts), bool)
        alive[pts_used2.cpu().numpy()] = True
        hp = remap[h_pt]
        mh = (hp >= 0) & alive[np.maximum(hp, 0)]
        obh = make_ob(h_img[mh], h_uv[mh])
        with torch.no_grad():
            eh = Problem(model, obh, X, T(hp[mh], torch.long), a.init_gopro_offset_ms, a.huber_px).residuals(th, X).norm(dim=-1)
        st_h = stats(eh, obh["s"])
        log(f"[ba] held-out reprojection ({int(i_held.sum())} images, predicted poses): {fmt_stats(st_h)}")
        np.savez_compressed(a.out / "holdout_obs.npz", obs_id=h_id[mh], image=h_img[mh], err=eh.cpu().numpy(),
                            image_names=np.array(names))
    # uncertainty of the clock / extrinsic parameters (from the last linearisation, Schur on points)
    L = prob.linearize(th, Xr)
    try:
        lam0 = 0.0
        # covariance of non-point params = S^-1 (S assembled without damping)
        n = model.n
        S = L["A"].clone()
        C = L["C"] + 1e-9 * torch.eye(3, dtype=DT, device=DEV)
        Ci = torch.linalg.inv(C)
        order = prob.order
        pt_sorted = prob.pt[order]
        bounds = torch.searchsorted(pt_sorted, torch.arange(0, prob.np_ + 1, 20000, device=DEV))
        bounds = torch.cat([bounds, torch.tensor([len(order)], device=DEV)]).unique()
        for a0, a1 in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
            o = order[a0:a1]
            p0, p1 = int(pt_sorted[a0]), int(pt_sorted[a1 - 1]) + 1
            F = torch.zeros(n + 1, p1 - p0, 3, dtype=DT, device=DEV)
            F.index_put_((L["ii"][o].reshape(-1), (prob.pt[o] - p0).repeat_interleave(NLOC)), L["B"][o].reshape(-1, 3), accumulate=True)
            F = F[:n]
            S -= torch.einsum("npc,pcd->npd", F, Ci[p0:p1]).reshape(n, -1) @ F.reshape(n, -1).T
        act = model.active
        cov = torch.zeros(n, n, dtype=DT, device=DEV)
        Sa = S[act][:, act]
        # robust-cost Hessian is 2x Gauss-Newton of 0.5*cost; scale by residual variance per unit weight
        dof = max(1, 2 * len(prob.pt) - int(act.sum()) - 3 * prob.np_)
        s2 = float(L["cost"]) / dof
        cov[act.nonzero()[:, 0][:, None], act.nonzero()[:, 0][None, :]] = torch.linalg.inv(Sa) * s2
        sd = torch.sqrt(torch.diagonal(cov).clamp(min=0))
    except Exception as ex:  # noqa: BLE001
        log(f"[ba] covariance failed: {ex}")
        sd = torch.full((model.n,), float("nan"), dtype=DT, device=DEV)
    del lam0

    # ----- outputs
    def ext(sid):
        o = model.o_eta[sid]
        X0m = model.X0[sid]
        Rx = X0m[:3, :3] @ so3_exp(th[o:o + 3][None])[0]
        tx = X0m[:3, 3] + X0m[:3, :3] @ th[o + 3:o + 6]
        Tm = torch.eye(4, dtype=DT, device=DEV)
        Tm[:3, :3], Tm[:3, 3] = Rx, tx
        d_rot = math.degrees(float(th[o:o + 3].norm()))
        d_t = 1000 * float(th[o + 3:o + 6].norm())
        return Tm.cpu().numpy(), d_rot, d_t, [math.degrees(float(x)) for x in sd[o:o + 3]], [1000 * float(x) for x in sd[o + 3:o + 6]]

    T_LR, dr_R, dt_R, sdr_R, sdt_R = ext(1)
    T_LG, dr_G, dt_G, sdr_G, sdt_G = ext(2)
    kn = th[: 6 * model.nk].view(-1, 6)
    res = dict(
        tracks=str(a.tracks), dataset=str(a.dataset), knot_dt_s=a.knot_dt,
        n_images=len(names), n_points=int(len(Xr)), n_obs=int(len(prob.pt)),
        time_offsets_ms=dict(left=float(th[model.o_d]), right=float(th[model.o_d + 1]), gopro=float(th[model.o_d + 2])),
        time_offsets_sd_ms=dict(left=float(sd[model.o_d]), right=float(sd[model.o_d + 1]), gopro=float(sd[model.o_d + 2])),
        gopro_time_offset_note="GoPro time = chirp-sync time + gopro offset + drift_ppm*1e-6*(t - t_mid_ms) + readout_ms*(v-cy)/H",
        gopro_drift_ppm=float(th[model.o_r]), gopro_drift_sd_ppm=float(sd[model.o_r]), t_mid_ms=t_mid,
        gopro_readout_ms=float(th[model.o_rho]), gopro_readout_sd_ms=float(sd[model.o_rho]),
        gopro_focal_scale=1 + float(th[model.o_f]), gopro_focal_scale_sd=float(sd[model.o_f]),
        gopro_k1k2=[float(th[model.o_k]), float(th[model.o_k + 1])],
        T_quest_left_from_gopro=T_LG.tolist(), gopro_ext_change=dict(rot_deg=dr_G, trans_mm=dt_G, sd_rot_deg=sdr_G, sd_trans_mm=sdt_G),
        T_quest_left_from_right=T_LR.tolist(), right_ext_change=dict(rot_deg=dr_R, trans_mm=dt_R, sd_rot_deg=sdr_R, sd_trans_mm=sdt_R),
        tracking_correction=dict(max_rot_deg=math.degrees(float(kn[:, :3].norm(dim=-1).max())),
                                 median_rot_deg=math.degrees(float(kn[:, :3].norm(dim=-1).median())),
                                 max_trans_mm=1000 * float(kn[:, 3:].norm(dim=-1).max()),
                                 median_trans_mm=1000 * float(kn[:, 3:].norm(dim=-1).median())),
        reprojection_initial=st0, reprojection_final=st1, reprojection_holdout=st_h,
        frame_times=str(a.frame_times) if a.frame_times else None, holdout=str(a.holdout) if a.holdout else None,
        dropped_streams=a.drop_streams,
        quest_readout_ms=float(th[model.o_q]), quest_readout_sd_ms=float(sd[model.o_q]),
        quest_lens={k: th[model.o_q + 1 + 3 * i:model.o_q + 4 + 3 * i].tolist() for i, k in enumerate(("left", "right"))},
        quest_lens_sd={k: sd[model.o_q + 1 + 3 * i:model.o_q + 4 + 3 * i].tolist() for i, k in enumerate(("left", "right"))},
    )
    # refined Quest-left trajectory at every headset sample (tracking + correction), e.g. to pose depth maps
    with torch.no_grad():
        tt = model.tr_t[(model.tr_t > t_lo) & (model.tr_t < t_hi)]
        th_l = th.clone()
        th_l[model.o_d] = 0
        dense = model.poses(th_l, tt, torch.zeros(len(tt), dtype=torch.long, device=DEV)).cpu().numpy()
    np.savez_compressed(a.out / "traj_refined.npz", t_ms=tt.cpu().numpy(), c2w_left=dense)
    (a.out / "ba_result.json").write_text(json.dumps(res, indent=2))
    log(f"[ba] offsets ms: L {res['time_offsets_ms']['left']:+.2f}±{res['time_offsets_sd_ms']['left']:.2f}  "
        f"R {res['time_offsets_ms']['right']:+.2f}±{res['time_offsets_sd_ms']['right']:.2f}  "
        f"G {res['time_offsets_ms']['gopro']:+.2f}±{res['time_offsets_sd_ms']['gopro']:.2f}; "
        f"drift {res['gopro_drift_ppm']:+.1f}±{res['gopro_drift_sd_ppm']:.1f} ppm; "
        f"readout {res['gopro_readout_ms']:+.2f}±{res['gopro_readout_sd_ms']:.2f} ms")
    log(f"[ba] GoPro extrinsic change {dr_G:.3f} deg / {dt_G:.2f} mm; right extrinsic change {dr_R:.3f} deg / {dt_R:.2f} mm; "
        f"tracking correction median {res['tracking_correction']['median_rot_deg']:.3f} deg / "
        f"{res['tracking_correction']['median_trans_mm']:.1f} mm, max {res['tracking_correction']['max_rot_deg']:.3f} deg / "
        f"{res['tracking_correction']['max_trans_mm']:.1f} mm")

    if a.no_dataset:
        return

    # refined RaDe-GS dataset for every image of the source dataset
    ds = a.out / "dataset"
    (ds / "sparse/0").mkdir(parents=True, exist_ok=True)
    src = a.dataset.resolve()
    gcam = {im["cam"] for im in images if stream_of(im["name"]) == "gopro"}
    fs = 1 + float(th[model.o_f])
    k1, k2 = float(th[model.o_k]), float(th[model.o_k + 1])
    resample = model.a.refine_gopro_distortion and (k1 != 0 or k2 != 0)
    new_f = {}
    if resample:
        for cid in gcam:
            new_f[cid] = gopro_reundistort(src, ds, [im["name"] for im in images if im["cam"] == cid], cams[cid], fs, k1, k2)
            log(f"[ba] GoPro images re-undistorted (k1 {k1:+.4f}, k2 {k2:+.4f}): f {cams[cid]['K'][0, 0]:.2f} -> {new_f[cid]:.2f} px")
    img_dir = ds / "images"
    if img_dir.is_symlink():
        img_dir.unlink()
    img_dir.mkdir(exist_ok=True)
    for im in images:
        dst = img_dir / im["name"]
        if resample and im["cam"] in gcam:
            continue
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink((src / "images" / im["name"]).resolve(), dst)
    lines = (src / "sparse/0/cameras.txt").read_text().splitlines()
    with open(ds / "sparse/0/cameras.txt", "w") as f:
        for l in lines:
            e = l.split()
            if not l.startswith("#") and e and int(e[0]) in gcam:
                fo = new_f.get(int(e[0]), float(e[4]) * fs)
                e[4], e[5] = f"{fo:.6f}", f"{fo:.6f}"
                l = " ".join(e)
            f.write(l + "\n")
    with torch.no_grad():
        c2w = model.poses(th, T(all_t), T(np.array([S_IDX[stream_of(im["name"])] for im in images]), torch.long)).cpu().numpy()
    write_images_txt(ds / "sparse/0/images.txt", [(im["name"], im["cam"], c2w[i]) for i, im in enumerate(images)])
    old = np.array([im["c2w"] for im in images])
    # the refined world differs from the prior world by a small similarity (gauge + corrected tracking scale);
    # carry the source point cloud along so the initialisation still sits on the geometry
    ql = np.array([S_IDX[stream_of(im["name"])] == 0 for im in images])
    sim = umeyama(old[ql, :3, 3], c2w[ql, :3, 3])
    transform_ply(src / "sparse/0/points3D.ply", ds / "sparse/0/points3D.ply", *sim)
    log(f"[ba] prior -> refined world: scale {sim[0]:.5f}, rotation {np.degrees(Rotation.from_matrix(sim[1]).magnitude()):.3f} deg, "
        f"translation {1000 * np.linalg.norm(sim[2]):.1f} mm (applied to points3D.ply)")
    res["prior_to_refined_sim3"] = dict(scale=sim[0], R=sim[1].tolist(), t=sim[2].tolist())
    (a.out / "ba_result.json").write_text(json.dumps(res, indent=2))
    dpos = np.linalg.norm(c2w[:, :3, 3] - old[:, :3, 3], axis=1)
    drot = np.degrees(Rotation.from_matrix(np.einsum("nji,njk->nik", old[:, :3, :3], c2w[:, :3, :3])).magnitude())
    for sname, sid in S_IDX.items():
        mm = np.array([S_IDX[stream_of(im["name"])] == sid for im in images])
        log(f"[ba] pose change vs input dataset, {sname}: median {1000 * np.median(dpos[mm]):.1f} mm / "
            f"{np.median(drot[mm]):.3f} deg, p90 {1000 * np.percentile(dpos[mm], 90):.1f} mm / {np.percentile(drot[mm], 90):.3f} deg")
    conv_src = src / "conversion.json"
    conv = json.loads(conv_src.read_text()) if conv_src.exists() else {}
    conv["ba_sync"] = {k: res[k] for k in ("tracks", "time_offsets_ms", "gopro_drift_ppm", "gopro_readout_ms",
                                            "gopro_focal_scale", "gopro_k1k2")}
    (ds / "conversion.json").write_text(json.dumps(conv, indent=2))
    log(f"[ba] refined dataset -> {ds}")
    del img_of_obs


if __name__ == "__main__":
    main()
