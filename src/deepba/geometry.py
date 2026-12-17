"""SO(3)/SE(3) helpers and the per-iteration geometry of DeepBA (paper Appendix A). T_i maps world -> camera i."""
import torch


def hat(w):
    x, y, z = w.unbind(-1); o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).view(*w.shape[:-1], 3, 3)


def _abc(w):
    """sin(t)/t, (1-cos t)/t^2, (t-sin t)/t^3 with Taylor branches."""
    t2 = (w * w).sum(-1); small = t2 < 1e-4
    s2 = torch.where(small, torch.ones_like(t2), t2); t = s2.sqrt()
    A = torch.where(small, 1 - t2 / 6, torch.sin(t) / t)
    B = torch.where(small, 0.5 - t2 / 24, 2 * torch.sin(t / 2) ** 2 / s2)
    C = torch.where(small, 1 / 6 - t2 / 120, (t - torch.sin(t)) / (s2 * t))
    return A[..., None, None], B[..., None, None], C[..., None, None]


def so3_exp(w):
    W = hat(w); A, B, _ = _abc(w)
    return torch.eye(3, device=w.device, dtype=w.dtype) + A * W + B * (W @ W)


def se3_exp(xi):
    """xi = (translation, rotation)."""
    v, w = xi[..., :3], xi[..., 3:]
    W = hat(w); A, B, C = _abc(w); W2 = W @ W; I = torch.eye(3, device=w.device, dtype=w.dtype)
    return I + A * W + B * W2, ((I + B * W + C * W2) @ v[..., None])[..., 0]


@torch.no_grad()
def so3_log(R):
    """Rotation vector, stable up to 180 deg (via the quaternion). Only used on detached state."""
    m = R.reshape(-1, 9); m00, m01, m02, m10, m11, m12, m20, m21, m22 = m.unbind(-1)
    q = torch.stack([
        torch.stack([1 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], -1),
        torch.stack([m21 - m12, 1 + m00 - m11 - m22, m10 + m01, m02 + m20], -1),
        torch.stack([m02 - m20, m10 + m01, 1 - m00 + m11 - m22, m21 + m12], -1),
        torch.stack([m10 - m01, m02 + m20, m21 + m12, 1 - m00 - m11 + m22], -1)], -2)
    k = q.diagonal(dim1=-2, dim2=-1).argmax(-1)
    q = q[torch.arange(len(q), device=q.device), k]
    q = q / q.norm(dim=-1, keepdim=True); q = torch.where(q[:, :1] < 0, -q, q)
    s = q[:, 1:].norm(dim=-1); ang = 2 * torch.atan2(s, q[:, 0])
    return (q[:, 1:] * torch.where(s < 1e-6, torch.full_like(s, 2.0), ang / s.clamp_min(1e-12))[:, None]).view(*R.shape[:-2], 3)


def unit(v, eps=1e-8):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def focal(phi):
    """Focal length in image widths from the log horizontal FOV (Eq. 19)."""
    return 0.5 / torch.tan((phi.exp() / 2).clamp(0.02, 1.5))


def rays(uv, f, aspect):
    """K^-1 [u, v, 1] for [0,1]^2 coordinates."""
    return torch.stack([(uv[..., 0] - .5) / f, (uv[..., 1] - .5) / (f * aspect), torch.ones_like(f)], -1)


def sample_grid(D, cam, uv):
    """Bilinear sampling (align_corners=False, border clamp) of D (N,C,H,W) at uv in camera `cam`. Also returns the stencil."""
    N, C, H, W = D.shape
    x = (uv[:, 0] * W - .5).clamp(0, W - 1); y = (uv[:, 1] * H - .5).clamp(0, H - 1)
    x0 = x.floor().clamp(max=W - 2); y0 = y.floor().clamp(max=H - 2); wx, wy = x - x0, y - y0
    base = (cam * H * W + y0.long() * W + x0.long())
    idx = torch.stack([base, base + 1, base + W, base + W + 1], 0)
    w = torch.stack([(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy], 0)
    flat = D.permute(0, 2, 3, 1).reshape(-1, C)
    return (flat[idx] * w[..., None]).sum(0), (idx, w)


def sampson(uvi, uvj, R, t, fi, fj, ai, aj):
    """Sampson distance in image widths; R,t map camera i -> camera j."""
    xi, xj = rays(uvi, fi, ai), rays(uvj, fj, aj)
    E = hat(unit(t)) @ R
    l = (E @ xi[..., None])[..., 0]; lt = (E.transpose(-1, -2) @ xj[..., None])[..., 0]
    num = (xj * l).sum(-1)
    den = ((l[..., :2] / fj[..., None]) ** 2).sum(-1) + ((lt[..., :2] / fi[..., None]) ** 2).sum(-1)
    return num.abs() / den.clamp_min(1e-12).sqrt()
