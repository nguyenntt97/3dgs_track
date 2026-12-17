"""DeepBA (arXiv 2611.18256) re-implemented from the paper. Choices the paper leaves open are marked GUESS.

A pair p=(i,j) is stored once, with its relative pose mapping camera i -> camera j (x_j = R x_i + t), i.e. T_ji in the
notation of Appendix A.4. Directed edges are [forward, inverse]; for edge e: src -> dst.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from geometry import focal, rays, sample_grid, sampson, se3_exp, so3_exp, so3_log, unit

GRID = 32


class SegAttn(nn.Module):
    """4-head dot-product attention of one query per segment over the segment's members."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.h = heads
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)          # GUESS: pre-norm
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, q, x, seg):
        n, d = q.shape; h = self.h
        x = self.nk(x)
        Q = self.q(self.nq(q)).view(n, h, -1); K = self.k(x).view(len(x), h, -1); V = self.v(x).view(len(x), h, -1)
        s = ((Q[seg] * K).sum(-1) / (d // h) ** 0.5).float()
        m = torch.full((n, h), -1e9, device=s.device).scatter_reduce(0, seg[:, None].expand(-1, h), s.detach(), "amax")
        e = (s - m[seg]).exp()
        z = torch.zeros(n, h, device=s.device).index_add(0, seg, e)
        w = (e / z[seg]).to(V.dtype)
        return self.o(torch.zeros(n, h, d // h, device=s.device, dtype=V.dtype).index_add(0, seg, w[..., None] * V).reshape(n, d))


class MPC(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w1p, self.w1m, self.w2m = (nn.Linear(2 * d, d) for _ in range(3))
        self.m2p, self.p2c = SegAttn(d), SegAttn(d)

    def forward(self, hc, hp, hm, src, dst, mp):
        e = torch.cat([hc[src], hc[dst]], -1)
        hp = hp + self.w1p(e)
        hm = hm + self.w1m(e)[mp]
        hm = hm + self.w2m(torch.cat([hm, hp[mp]], -1))
        hp = hp + self.m2p(hp, hm, mp)
        return hc + self.p2c(hc, hp, dst), hp, hm


def head(d, h, out):                                                 # GUESS: depth/width/activation; zero-init output
    m = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, out))
    nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    return m


class DeepBA(nn.Module):
    def __init__(self, d=128, layers=4, head_width=220, conv_width=256, eq11="rotated", epi="aspect"):
        super().__init__()
        self.eq11, self.epi = eq11, epi                                 # ablation switches, see model_opts()
        self.ecam = nn.Parameter(torch.randn(d) * 0.02)
        self.ep, self.em = nn.Linear(14, d), nn.Linear(12, d)
        self.blocks = nn.ModuleList(MPC(d) for _ in range(layers))
        self.h_abs, self.h_fov, self.h_rel = head(d, head_width, 6), head(d, head_width, 1), head(d, head_width, 6)
        self.nd = nn.LayerNorm(d)
        self.conv = nn.Sequential(nn.Conv2d(d + 1, conv_width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(conv_width, conv_width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(conv_width, 1, 3, padding=1))
        nn.init.zeros_(self.conv[-1].weight); nn.init.zeros_(self.conv[-1].bias)

    def forward(self, s, g):
        """One refinement iteration: state -> delta."""
        fp, fm = features(s, g, self.epi)
        src, dst, mp, udst = g["src"], g["dst"], g["mp"], g["udst"]
        N, P = len(s["phi"]), len(g["pairs"])
        hc, hp, hm = self.ecam.expand(N, -1), self.ep(fp), self.em(fm)
        for b in self.blocks:
            hc, hp, hm = b(hc, hp, hm, src, dst, mp)
        with torch.autocast("cuda", enabled=False):
            hc, hp, hm = hc.float(), hp.float(), hm.float()
            dr = self.h_rel(hp); fwd, inv = dr[:P], dr[P:]
            # Eq. 11 averages the prediction for T_ij with minus the one for its inverse. GUESS: the inverse prediction is
            # first rotated into the stored direction's frame (inverse of R' = exp(w) R is exp(-R^T w) R^T).
            back = (lambda v: (s["Rr"] @ v[..., None])[..., 0]) if self.eq11 == "rotated" else (lambda v: v)   # "literal": Eq. 11 as printed
            dt = 0.5 * (fwd[:, :3] - back(inv[:, :3])); dw = 0.5 * (fwd[:, 3:] - back(inv[:, 3:]))
            idx, w = g["stencil"]
            C = hm.shape[-1]
            acc = torch.zeros(N * GRID * GRID, C, device=hm.device); cnt = torch.zeros(N * GRID * GRID, device=hm.device)
            for k in range(4):
                acc = acc.index_add(0, idx[k], hm * w[k][:, None]); cnt = cnt.index_add(0, idx[k], w[k])
            mean = self.nd(acc / cnt.clamp_min(1e-4)[:, None]) * (cnt > 1e-4)[:, None]
            x = torch.cat([mean, torch.log1p(cnt)[:, None]], -1).view(N, GRID, GRID, C + 1).permute(0, 3, 1, 2)
            return dict(abs=self.h_abs(hc), phi=self.h_fov(hc)[:, 0], dt=dt, dw=dw, D=self.conv(x)[:, 0])


def prepare(b):
    """Precompute the directed-edge indexing of a batch."""
    i, j = b["pairs"].T; P = len(i); pid, uv = b["pid"], b["uv"]
    g = dict(b, src=torch.cat([i, j]), dst=torch.cat([j, i]), mp=torch.cat([pid, pid + P]),
             usrc=torch.cat([uv[:, :2], uv[:, 2:]]), udst=torch.cat([uv[:, 2:], uv[:, :2]]))
    g["msrc"], g["mdst"] = g["src"][g["mp"]], g["dst"][g["mp"]]
    dummy = torch.zeros(len(b["f"]), 1, GRID, GRID, device=uv.device)
    g["stencil"], g["stencil_src"] = sample_grid(dummy, g["mdst"], g["udst"])[1], sample_grid(dummy, g["msrc"], g["usrc"])[1]
    return g


def init_state(g, noise=0.0, gen=None):
    """Identity poses, FOV 1 rad, depth 1, plus noise. GUESS: relative directions start at +z; std is a guess too."""
    N, P, dev = len(g["f"]), len(g["pairs"]), g["uv"].device
    r = lambda *s: torch.randn(*s, device=dev, generator=gen) * noise
    R, t = se3_exp(r(N, 6))
    return dict(R=R, t=t, phi=r(N), D=r(N, GRID, GRID), Rr=so3_exp(r(P, 3)),
                tr=unit(r(P, 3) + torch.tensor([0., 0., 1.], device=dev)))


def update(s, d):
    R, t = se3_exp(d["abs"])
    return dict(R=R @ s["R"], t=(R @ s["t"][..., None])[..., 0] + t, phi=s["phi"] + d["phi"], D=s["D"] + d["D"],
                Rr=so3_exp(d["dw"]) @ s["Rr"], tr=unit(s["tr"] + d["dt"]))


def detach(s):
    orth = lambda R: 1.5 * R - 0.5 * R @ R.transpose(-1, -2) @ R       # one Newton step back onto SO(3)
    return {k: orth(v.detach()) if k in ("R", "Rr") else v.detach() for k, v in s.items()}


def rel_abs(s, g):
    """Relative pose i -> j of every stored pair from the absolute poses."""
    i, j = g["pairs"].T
    R = s["R"][j] @ s["R"][i].transpose(-1, -2)
    return R, s["t"][j] - (R @ s["t"][i][..., None])[..., 0]


def both(R, t):
    Ri = R.transpose(-1, -2)
    return torch.cat([R, Ri]), torch.cat([t, -(Ri @ t[..., None])[..., 0]])


def gather(D, st):
    return (D.reshape(-1)[st[0]] * st[1]).sum(0)


def residuals(s, g):
    """Eq. 23-25 for both directions: reprojection rho, 3D residual, destination point."""
    f = focal(s["phi"]); a = g["aspect"]; ms, md = g["msrc"], g["mdst"]
    R, t = both(*rel_abs(s, g)); R, t = R[g["mp"]], t[g["mp"]]
    Ps = rays(g["usrc"], f[ms], a[ms]) * gather(s["D"], g["stencil_src"]).clamp(-6, 6).exp()[:, None]
    Pd = rays(g["udst"], f[md], a[md]) * gather(s["D"], g["stencil"]).clamp(-6, 6).exp()[:, None]
    X = (R @ Ps[..., None])[..., 0] + t
    z = X[:, 2].clamp_min(0.05)                                       # GUESS: how points behind the camera are handled
    uv = torch.stack([f[md] * X[:, 0] / z + .5, f[md] * a[md] * X[:, 1] / z + .5], -1)
    return uv - g["udst"], Pd - X, Pd


@torch.no_grad()
def model_opts(args):
    """Model switches stored in a checkpoint's args (older checkpoints: the defaults)."""
    return {k: args.get(k, d) for k, d in (("eq11", "rotated"), ("epi", "aspect"))}


def features(s, g, epi="aspect"):
    f, a, ms, md, mp = focal(s["phi"]), g["aspect"], g["msrc"], g["mdst"], g["mp"]
    Rr, tr = both(s["Rr"], s["tr"]); Ra, ta = both(*rel_abs(s, g)); ta = unit(ta)
    ax = torch.cross(ta, tr, dim=-1); sn = ax.norm(dim=-1, keepdim=True)
    ang = torch.atan2(sn, (ta * tr).sum(-1, keepdim=True))
    fp = torch.cat([tr, so3_log(Rr), s["phi"][g["src"]][:, None], s["phi"][g["dst"]][:, None],
                    ax / sn.clamp_min(1e-8) * ang, so3_log(Rr @ Ra.transpose(-1, -2))], -1)
    # epipolar offset under the directly predicted relative pose (Eq. 22)
    xs, xd = rays(g["usrc"], f[ms], a[ms]), rays(g["udst"], f[md], a[md])
    l = torch.cross(tr[mp], (Rr[mp] @ xs[..., None])[..., 0], dim=-1)
    eps = -f[md][:, None] * l[:, :2] * (l * xd).sum(-1, keepdim=True) / (l[:, :2] ** 2).sum(-1, keepdim=True).clamp_min(1e-8)
    if epi == "aspect":                                                # GUESS: y in [0,1] units of a non-square image; "literal": Eq. 22 as printed
        eps = torch.stack([eps[:, 0], eps[:, 1] * a[md]], -1)
    rho, d3, Pd = residuals(s, g)
    c = lambda x: x.clamp(-5, 5)                                      # GUESS: guards against outliers
    return c(fp), torch.cat([g["usrc"], g["udst"], c(eps), c(rho), Pd.norm(dim=-1, keepdim=True).log(), c(d3)], -1)


def huber(r, b):
    return torch.where(r < b, 0.5 * r * r / b, r - 0.5 * b)


def gt_terms(g):
    """GT relative poses, log-FOV and the Cauchy weight of each match (gamma in image widths, GUESS)."""
    i, j = g["pairs"].T; pid, uv = g["pid"], g["uv"]
    R = g["R"][j] @ g["R"][i].transpose(-1, -2); t = g["t"][j] - (R @ g["t"][i][..., None])[..., 0]
    e = sampson(uv[:, :2], uv[:, 2:], R[pid], t[pid], g["f"][i][pid], g["f"][j][pid], g["aspect"][i][pid], g["aspect"][j][pid])
    w = 5e-3 ** 2 / (5e-3 ** 2 + e ** 2)
    return dict(R=R, t=unit(t), phi=torch.log(2 * torch.atan(0.5 / g["f"])), w=torch.cat([w, w]))


def pose_dist(Ra, ta, Rb, tb):
    return (1 - ((Ra * Rb).sum((-1, -2)) - 1) / 2) + (1 - (unit(ta) * unit(tb)).sum(-1))


def loss_fn(s, d, g, gt, l2d=1.0, l3d=0.1, lfp=0.1):
    Ra, ta = rel_abs(s, g)
    rel = pose_dist(s["Rr"], s["tr"], gt["R"], gt["t"]).mean()
    ab = pose_dist(Ra, ta, s["Rr"].detach(), s["tr"].detach()).mean()
    fov = huber((s["phi"] - gt["phi"]).abs(), 1.0).mean()
    rho, d3, _ = residuals(s, g)
    nrm = lambda x: (x * x).sum(-1).add(1e-12).sqrt()
    r2, r3 = (gt["w"] * huber(nrm(rho), 0.01)).mean(), (gt["w"] * huber(nrm(d3), 0.01)).mean()
    fp = sum(v.abs().mean() for v in d.values())                      # GUESS: mean per component, summed
    return rel + ab + fov + l2d * r2 + l3d * r3 + lfp * fp, dict(rel=rel, abs=ab, fov=fov, r2d=r2, r3d=r3)


@torch.no_grad()
def run(model, g, K=100, noise=0.0, gen=None, gt_focal=False, trace=None):
    s = init_state(g, noise, gen)
    phi = torch.log(2 * torch.atan(0.5 / g["f"]))
    for _ in range(K):
        if gt_focal:
            s["phi"] = phi.clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = model(s, g)
        s = detach(update(s, d))
        if trace is not None:
            trace.append(s)
    if gt_focal:
        s["phi"] = phi.clone()
    return s
