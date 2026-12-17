"""Checks of the geometry on a synthetic scene: the GT state must have zero residuals in every feature and loss term."""
import numpy as np
import torch

from data import collate
from metrics import pair_errors, summarize
from model import DeepBA, GRID, features, gt_terms, init_state, loss_fn, prepare, rel_abs, update
from geometry import se3_exp, so3_exp, so3_log, unit


def synthetic(n=6, m=200, seed=0):
    """Cameras on an arc looking at a fronto-parallel-ish constant-depth scene so that a 32x32 depth grid is exact enough."""
    rng = np.random.default_rng(seed); R, t = [], []
    for k in range(n):
        Rk = so3_exp(torch.tensor(rng.normal(0, .15, 3))).numpy(); R.append(Rk); t.append(rng.normal(0, .3, 3))
    R, t = np.array(R, np.float32), np.array(t, np.float32); f, a = np.linspace(.9, 1.3, n).astype(np.float32), np.linspace(.6, 1.6, n).astype(np.float32)
    X = np.c_[rng.uniform(-.8, .8, (m, 2)), rng.uniform(3.5, 4.5, m)].astype(np.float32)
    P, uv, pid = [], [], []; proj = []
    for k in range(n):
        c = X @ R[k].T + t[k]; proj.append((np.c_[f[k] * c[:, 0] / c[:, 2] + .5, f[k] * a[k] * c[:, 1] / c[:, 2] + .5], c[:, 2]))
    for i in range(n):
        for j in range(i + 1, n):
            P.append((i, j)); uv.append(np.c_[proj[i][0], proj[j][0]]); pid.append(np.full(m, len(P) - 1))
    g = dict(pairs=np.array(P), uv=np.concatenate(uv).astype(np.float32), pid=np.concatenate(pid), R=R, t=t, f=f, aspect=a)
    return g, proj


if __name__ == "__main__":
    g0, proj = synthetic()
    w = torch.randn(1000, 3, dtype=torch.double); w = w / w.norm(dim=-1, keepdim=True) * torch.rand(1000, 1, dtype=torch.double) * 3.14
    assert (so3_log(so3_exp(w)) - w).abs().max() < 1e-6
    xi = torch.randn(50, 6, dtype=torch.double); M = torch.zeros(50, 4, 4, dtype=torch.double)
    R, t = se3_exp(xi); G = torch.zeros(50, 4, 4, dtype=torch.double); G[:, :3, :3] = torch.cross(torch.eye(3, dtype=torch.double).expand(50, 3, 3), xi[:, None, 3:].expand(50, 3, 3), dim=-1); G[:, :3, 3] = xi[:, :3]
    E = torch.matrix_exp(G); E2 = torch.matrix_exp(-G)
    ok = lambda E: (E[:, :3, :3] - R).abs().max() < 1e-8 and (E[:, :3, 3] - t).abs().max() < 1e-8
    G[:, :3, :3] = G[:, :3, :3].transpose(-1, -2); assert ok(E) or ok(torch.matrix_exp(G)), "se3_exp"
    g = prepare(collate([g0])); gt = gt_terms(g)
    assert gt["w"].min() > .999, "GT epipolar geometry does not match the projections"
    i, j = g["pairs"].T; s = init_state(g)
    s.update(R=g["R"], t=g["t"], phi=gt["phi"], Rr=gt["R"], tr=gt["t"])
    fp, fm = features(s, g)
    print("GT state: |pose-graph residual| max %.1e, |epipolar| max %.1e" % (fp[:, 8:].abs().max(), fm[:, 4:6].abs().max()))
    assert fp[:, 8:].abs().max() < 5e-3 and fm[:, 4:6].abs().max() < 1e-4
    # exact depths instead of the grid: the reprojection and 3D residuals must vanish
    import model as M_
    z = torch.cat([torch.from_numpy(np.concatenate([proj[b][1] for a, b in g0["pairs"]])), torch.from_numpy(np.concatenate([proj[a][1] for a, b in g0["pairs"]]))]).float().cuda().log()
    zs = torch.cat([z[len(z) // 2:], z[:len(z) // 2]]); old = M_.gather
    M_.gather = lambda D, st: zs if st is g["stencil_src"] else z
    rho, d3, _ = M_.residuals(s, g); M_.gather = old
    print("exact depth: |rho| max %.1e, |d3| max %.1e" % (rho.abs().max(), d3.abs().max())); assert rho.abs().max() < 1e-4 and d3.abs().max() < 1e-3
    e = pair_errors(s["R"].cpu(), s["t"].cpu(), g0["R"], g0["t"]); assert summarize(*e)["AUC@30"] > 99.5
    net = DeepBA().cuda(); print("parameters %.3f M (paper 2.04 M)" % (sum(p.numel() for p in net.parameters()) / 1e6))
    s = init_state(g, .01); d = net(s, g); L, parts = loss_fn(update(s, d), d, g, gt); L.backward()
    print("loss at init", {k: round(v.item(), 3) for k, v in parts.items()})
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()); print("all checks passed")
