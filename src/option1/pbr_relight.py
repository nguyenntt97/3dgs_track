"""Real-time PBR Environment-Map Shading & Relighting for Stateful 3D Gaussians.

Z-up spherical equirectangular coordinates (matching MVHumanNet world convention):
  theta in [0, pi] from +Z zenith down to -Z nadir
  phi in [-pi, pi] azimuth around (X, Y) plane
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Real spherical harmonic constants (bands l=0, 1, 2)
_C0 = 0.28209479177387814
_C1 = 0.4886025119029199
_C2_0 = 1.0925484305920792
_C2_1 = 0.31539156525252005
_C2_2 = 0.5462742152960396

# Ramamoorthi-Hanrahan Lambertian cosine convolution weights for l=0, 1, 2
_A_LM = (
    math.pi,
    2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0, 2.0 * math.pi / 3.0,
    math.pi / 4.0, math.pi / 4.0, math.pi / 4.0, math.pi / 4.0, math.pi / 4.0,
)


def _sh_basis_9(dirs: torch.Tensor) -> torch.Tensor:
    """Evaluate 9 real SH basis functions on unit directions (..., 3) -> (..., 9)."""
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    ones = torch.ones_like(x)
    return torch.stack([
        _C0 * ones,
        _C1 * y,
        _C1 * z,
        _C1 * x,
        _C2_0 * x * y,
        _C2_0 * y * z,
        _C2_1 * (3.0 * z * z - 1.0),
        _C2_0 * x * z,
        _C2_2 * (x * x - y * y),
    ], dim=-1)


def _dirs_to_equirect_grid(dirs: torch.Tensor) -> torch.Tensor:
    """Map unit Z-up directions (N, 3) -> normalized grid_sample coords (1, N, 1, 2)."""
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2].clamp(-1.0 + 1e-5, 1.0 - 1e-5)
    theta = torch.acos(z)                  # [0, pi], 0=+Z (top row)
    # Guard atan2 gradient at exact pole (x=0, y=0)
    safe_x = torch.where((x.abs() + y.abs()) < 1e-6, torch.full_like(x, 1e-6), x)
    phi = torch.atan2(y, safe_x)           # [-pi, pi]
    gx = phi / math.pi                     # [-1, 1]
    gy = 2.0 * (theta / math.pi) - 1.0     # [-1, 1], -1 at +Z zenith
    return torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)


def _blur_env(env: torch.Tensor) -> torch.Tensor:
    """Smooth spherical blur with circular phi wrap and replicate theta clamping."""
    # env: (1, 3, H, W)
    pad_phi = F.pad(env, (1, 1, 0, 0), mode="circular")
    pad_all = F.pad(pad_phi, (0, 0, 1, 1), mode="replicate")
    k = torch.tensor(
        [[1.0, 2.0, 1.0],
         [2.0, 4.0, 2.0],
         [1.0, 2.0, 1.0]],
        device=env.device,
        dtype=env.dtype,
    ) / 16.0
    kernel = k.view(1, 1, 3, 3).repeat(env.shape[1], 1, 1, 1)
    return F.conv2d(pad_all, kernel, groups=env.shape[1])


def build_specular_mips(env_map: torch.Tensor) -> List[torch.Tensor]:
    """Build 4 roughness mip levels from an HDR equirectangular env map (3, H, W) or (1, 3, H, W)."""
    if env_map.dim() == 3:
        m0 = env_map.unsqueeze(0)
    else:
        m0 = env_map
    mips = [m0]
    cur = m0
    for _ in range(3):
        cur = _blur_env(_blur_env(cur))
        cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
        mips.append(cur)
    return mips


def _env_brdf_approx(roughness: torch.Tensor, ndotv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Analytic Karis/Lazarov split-sum BRDF approximation -> (scale, bias)."""
    c0 = torch.tensor([-1.0, -0.0275, -0.572, 0.022], device=roughness.device, dtype=roughness.dtype)
    c1 = torch.tensor([1.0, 0.0425, 1.04, -0.04], device=roughness.device, dtype=roughness.dtype)
    r = roughness * c0.unsqueeze(0) + c1.unsqueeze(0)  # (N, 4)
    nv = ndotv.squeeze(-1).clamp(0.0, 1.0)
    a004 = torch.minimum(r[:, 0] * r[:, 0], torch.exp2(-9.28 * nv)) * r[:, 0] + r[:, 1]
    scale = (-1.04 * a004 + r[:, 2]).clamp(0.0, 1.0).unsqueeze(-1)
    bias = (1.04 * a004 + r[:, 3]).clamp(0.0, 1.0).unsqueeze(-1)
    return scale, bias


class EnvLight(nn.Module):
    """Learnable Z-up HDR equirectangular environment map with optional live residual."""

    def __init__(self, height: int = 32, width: int = 64, feat_dim: int = 64):
        super().__init__()
        self.height = height
        self.width = width

        # Initialize near neutral white studio lighting: softplus(0.55) ≈ 1.0
        init_log = torch.full((1, 3, height, width), 0.55)
        self.log_env = nn.Parameter(init_log)

        # Lightweight live env residual predictor from pooled global multi-view feature
        self.res_mlp = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 3 * height * width),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

        # Precompute Z-up spherical grid, solid-angle weights, and 9 SH basis maps
        d_theta = math.pi / height
        d_phi = 2.0 * math.pi / width
        theta = (torch.arange(height, dtype=torch.float32) + 0.5) * d_theta
        phi = -math.pi + (torch.arange(width, dtype=torch.float32) + 0.5) * d_phi
        th_g, ph_g = torch.meshgrid(theta, phi, indexing="ij")
        sin_th = torch.sin(th_g)
        dirs = torch.stack([
            sin_th * torch.cos(ph_g),
            sin_th * torch.sin(ph_g),
            torch.cos(th_g),
        ], dim=-1)  # (H, W, 3)

        solid_angle = sin_th * d_theta * d_phi  # (H, W)
        sh_basis = _sh_basis_9(dirs).permute(2, 0, 1)  # (9, H, W)
        a_lm = torch.tensor(_A_LM, dtype=torch.float32).view(9, 1)

        self.register_buffer("solid_angle", solid_angle, persistent=False)
        self.register_buffer("sh_basis", sh_basis, persistent=False)
        self.register_buffer("a_lm", a_lm, persistent=False)

    def get_env_map(self, global_feat: torch.Tensor | None = None, env_override: torch.Tensor | None = None) -> torch.Tensor:
        """Return positive HDR env map (3, H, W)."""
        if env_override is not None:
            return env_override.clamp(min=0.0)
        log_e = self.log_env
        if global_feat is not None:
            gf = global_feat.view(1, -1)
            delta = 0.5 * torch.tanh(self.res_mlp(gf).view(1, 3, self.height, self.width))
            log_e = log_e + delta
        return F.softplus(log_e).squeeze(0).clamp(min=1e-4, max=20.0)

    def compute_sh_irradiance(self, env_map: torch.Tensor) -> torch.Tensor:
        """Project HDR env map (3, H, W) -> 2nd-order Lambertian irradiance SH coeffs (9, 3)."""
        w_env = env_map * self.solid_angle.unsqueeze(0)  # (3, H, W)
        # (9, HW) @ (HW, 3) -> (9, 3)
        sh_radiance = torch.matmul(
            self.sh_basis.view(9, -1),
            w_env.view(3, -1).transpose(0, 1),
        )
        return sh_radiance * self.a_lm

    def build_mips(self, env_map: torch.Tensor) -> List[torch.Tensor]:
        return build_specular_mips(env_map)


def pbr_shade(
    xyz_world: torch.Tensor,
    normals_world: torch.Tensor,
    albedo: torch.Tensor,
    roughness: torch.Tensor,
    metallic: torch.Tensor,
    ao: torch.Tensor,
    campos: torch.Tensor,
    env_map: torch.Tensor,
    sh_irrad: torch.Tensor,
    spec_mips: List[torch.Tensor],
) -> torch.Tensor:
    """Evaluate split-sum PBR shading for N Gaussians under an HDR environment map.

    Returns:
        srgb: (N, 3) shaded colors in [0, 1] suitable for colors_precomp rasterization.
    """
    n = F.normalize(normals_world, dim=-1, eps=1e-6)
    v = F.normalize(campos.view(1, 3) - xyz_world, dim=-1, eps=1e-6)
    ndotv = (n * v).sum(dim=-1, keepdim=True).clamp(min=0.05, max=1.0)

    # Diffuse Lambertian irradiance via 9-band SH
    Y = _sh_basis_9(n)  # (N, 9)
    E_diff = torch.matmul(Y, sh_irrad).clamp(min=0.0)  # (N, 3)

    # Reflection vector for specular IBL lookup
    r = F.normalize(2.0 * ndotv * n - v, dim=-1, eps=1e-6)
    grid = _dirs_to_equirect_grid(r)  # (1, N, 1, 2)

    # Trilinear mip selection by roughness * (len(spec_mips) - 1)
    max_mip = len(spec_mips) - 1
    lod = (roughness.squeeze(-1).clamp(0.0, 1.0) * max_mip)  # (N,)
    mip_samples = torch.stack([
        F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=False)
        .squeeze(0).squeeze(-1).transpose(0, 1)
        for m in spec_mips
    ], dim=0)  # (M, N, 3)

    idx0 = lod.floor().long().clamp(0, max_mip)
    idx1 = (idx0 + 1).clamp(0, max_mip)
    frac = (lod - idx0.float()).unsqueeze(-1)  # (N, 1)
    n_idx = torch.arange(xyz_world.shape[0], device=xyz_world.device)
    L_spec = (1.0 - frac) * mip_samples[idx0, n_idx] + frac * mip_samples[idx1, n_idx]

    # Karis split-sum specular: Fresnel is already integrated inside (brdf_scale, brdf_bias)
    F0 = 0.04 * (1.0 - metallic) + albedo * metallic
    brdf_scale, brdf_bias = _env_brdf_approx(roughness, ndotv)
    specular = L_spec * (F0 * brdf_scale + brdf_bias)

    # Energy-conserving diffuse via Schlick-roughness Fresnel
    f_rough = F0 + (torch.maximum(1.0 - roughness, F0) - F0) * (1.0 - ndotv).pow(5)
    kD = (1.0 - f_rough) * (1.0 - metallic)
    diffuse = kD * albedo * (E_diff / math.pi)
    linear_rgb = ao * (diffuse + specular)

    # Smooth highlight roll-off + linear-to-sRGB gamma (clamp before pow for safe grads)
    tonemapped = (linear_rgb / (1.0 + 0.15 * linear_rgb)).clamp(min=1e-5, max=1.0)
    return tonemapped.pow(1.0 / 2.2)


def pbr_regularization_loss(
    env_map: torch.Tensor,
    sh_irrad: torch.Tensor,
    normal_local: torch.Tensor,
    metallic: torch.Tensor,
    ao: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute physical decomposition regularizers preventing albedo/env collapse."""
    log_e = torch.log(env_map.clamp(min=1e-4))
    tv_h = (log_e[:, 1:, :] - log_e[:, :-1, :]).abs().mean()
    tv_w = (log_e[:, :, 1:] - log_e[:, :, :-1]).abs().mean()
    env_tv = tv_h + tv_w

    # Mean irradiance around 1.0 + weak white-balance chroma anchor
    mean_irrad = (sh_irrad[0] * _C0 / math.pi).clamp(min=1e-4)
    env_wb = (mean_irrad.mean() - 1.0).pow(2) + 0.5 * (mean_irrad - mean_irrad.mean()).pow(2).mean()

    norm_reg = (1.0 - normal_local[:, 2]).mean()
    mat_reg = metallic.mean() + 2.0 * (1.0 - ao).pow(2).mean()
    return {
        "env_tv": env_tv,
        "env_wb": env_wb,
        "norm_reg": norm_reg,
        "mat_reg": mat_reg,
    }


def make_preset_env_maps(device: torch.device, height: int = 32, width: int = 64) -> Dict[str, torch.Tensor]:
    """Create 4 distinct Z-up HDR (3, H, W) preset environment maps for relighting tests."""
    d_theta = math.pi / height
    d_phi = 2.0 * math.pi / width
    theta = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * d_theta
    phi = -math.pi + (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * d_phi
    th_g, ph_g = torch.meshgrid(theta, phi, indexing="ij")
    sin_th = torch.sin(th_g)
    dirs = torch.stack([
        sin_th * torch.cos(ph_g),
        sin_th * torch.sin(ph_g),
        torch.cos(th_g),
    ], dim=-1)  # (H, W, 3)

    def directional_lobe(light_dir: Tuple[float, float, float], color: Tuple[float, float, float], power: float, intensity: float) -> torch.Tensor:
        ld = F.normalize(torch.tensor(light_dir, device=device, dtype=torch.float32), dim=0)
        dot = (dirs * ld.view(1, 1, 3)).sum(dim=-1).clamp(min=0.0)
        col = torch.tensor(color, device=device, dtype=torch.float32).view(3, 1, 1)
        return col * (dot.pow(power).unsqueeze(0) * intensity)

    def ambient(color: Tuple[float, float, float], intensity: float) -> torch.Tensor:
        return torch.tensor(color, device=device, dtype=torch.float32).view(3, 1, 1).expand(3, height, width) * intensity

    # 1. Warm Sunset: strong low golden sun + cool purple/blue twilight fill
    warm_sunset = (
        ambient((0.25, 0.28, 0.55), 0.35)
        + directional_lobe((0.9, 0.3, 0.25), (1.0, 0.48, 0.18), 8.0, 6.0)
        + directional_lobe((-0.7, -0.5, 0.4), (0.35, 0.45, 0.95), 2.0, 1.2)
    )

    # 2. Cool Studio Rim: crisp cyan-blue key + magenta opposite rim
    cool_studio_rim = (
        ambient((0.18, 0.22, 0.30), 0.30)
        + directional_lobe((0.2, 0.9, 0.4), (0.55, 0.85, 1.0), 10.0, 5.5)
        + directional_lobe((-0.8, -0.6, 0.3), (1.0, 0.30, 0.75), 12.0, 4.5)
    )

    # 3. Overhead Spotlight: dramatic bright top spot + dim neutral floor bounce
    overhead_spotlight = (
        ambient((0.15, 0.15, 0.18), 0.20)
        + directional_lobe((0.0, 0.0, 1.0), (1.0, 0.96, 0.88), 16.0, 9.0)
        + directional_lobe((0.5, -0.5, -0.5), (0.4, 0.4, 0.45), 2.0, 0.4)
    )

    # 4. Green Forest: dappled canopy green zenith + mossy ambient + warm shaft
    green_forest = (
        ambient((0.18, 0.40, 0.22), 0.45)
        + directional_lobe((0.2, 0.3, 0.9), (0.55, 1.0, 0.45), 4.0, 3.8)
        + directional_lobe((-0.6, 0.7, 0.4), (0.95, 0.90, 0.55), 12.0, 3.2)
    )

    return {
        "warm_sunset": warm_sunset,
        "cool_studio_rim": cool_studio_rim,
        "overhead_spotlight": overhead_spotlight,
        "green_forest": green_forest,
    }
