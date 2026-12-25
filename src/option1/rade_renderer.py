"""Differentiable 3DGS / RaDe-GS rasterization wrapper for raw Gaussian tensors."""

from __future__ import annotations

import math
from typing import Dict

import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def _fov_from_K(K: torch.Tensor, width: int, height: int) -> tuple[float, float]:
    fx = float(K[0, 0].item())
    fy = float(K[1, 1].item())
    fovx = 2.0 * math.atan(width / (2.0 * fx))
    fovy = 2.0 * math.atan(height / (2.0 * fy))
    return fovx, fovy


def _projection_matrix(znear: float, zfar: float, fovx: float, fovy: float, K: torch.Tensor, width: int, height: int, device: torch.device) -> torch.Tensor:
    fx = float(K[0, 0].item())
    fy = float(K[1, 1].item())
    cx = float(K[0, 2].item())
    cy = float(K[1, 2].item())

    P = torch.zeros(4, 4, device=device, dtype=torch.float32)
    P[0, 0] = 2.0 * fx / float(width)
    P[1, 1] = 2.0 * fy / float(height)
    P[0, 2] = 2.0 * cx / float(width) - 1.0
    P[1, 2] = 2.0 * cy / float(height) - 1.0
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def render_gaussians(
    means3D: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    shs: torch.Tensor | None = None,
    K: torch.Tensor | None = None,
    w2c: torch.Tensor | None = None,
    width: int = 0,
    height: int = 0,
    bg_color: torch.Tensor | None = None,
    sh_degree: int = 0,
    kernel_size: float = 0.1,
    require_depth: bool = False,
    colors_precomp: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Render raw 3D Gaussian tensors from a single camera view using RaDe-GS rasterizer.

    Args:
        means3D: (N, 3) world coordinates
        scales: (N, 3) positive scales
        rotations: (N, 4) unit quaternions (w, x, y, z)
        opacities: (N, 1) in [0, 1]
        shs: optional (N, (sh_degree+1)^2, 3) SH coefficients
        colors_precomp: optional (N, 3) precomputed RGB colors (e.g. PBR-shaded or intrinsic maps)
        K: (3, 3) intrinsics
        w2c: (4, 4) world-to-camera matrix (OpenCV convention)
    """
    if shs is None and colors_precomp is None:
        raise ValueError("Either shs or colors_precomp must be provided to render_gaussians.")
    if K is None or w2c is None:
        raise ValueError("K and w2c must be provided to render_gaussians.")

    device = means3D.device
    if bg_color is None:
        bg_color = torch.zeros(3, device=device, dtype=torch.float32)

    fovx, fovy = _fov_from_K(K, width, height)
    proj = _projection_matrix(0.01, 100.0, fovx, fovy, K, width, height, device)
    world_view_transform = w2c.transpose(0, 1).contiguous()
    full_proj_transform = (proj @ w2c).transpose(0, 1).contiguous()
    c2w = torch.linalg.inv(w2c)
    campos = c2w[:3, 3].contiguous()

    screenspace_points = torch.zeros_like(means3D, dtype=means3D.dtype, requires_grad=True, device=device)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(height),
        image_width=int(width),
        tanfovx=math.tan(fovx * 0.5),
        tanfovy=math.tan(fovy * 0.5),
        kernel_size=kernel_size,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=world_view_transform,
        projmatrix=full_proj_transform,
        sh_degree=sh_degree,
        campos=campos,
        prefiltered=False,
        require_depth=require_depth,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    rendered_image, radii, expected_depth, median_depth, rendered_alpha, rendered_normal = rasterizer(
        means3D=means3D,
        means2D=screenspace_points,
        shs=shs if colors_precomp is None else None,
        colors_precomp=colors_precomp,
        opacities=opacities,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
    )

    return {
        "render": rendered_image,
        "alpha": rendered_alpha,
        "expected_depth": expected_depth,
        "median_depth": median_depth,
        "normal": rendered_normal,
        "radii": radii,
    }
