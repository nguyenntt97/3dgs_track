"""Phase 2: 2-Stage Depth-Free Displaced-Surface Canonical PBR HumanGS Decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CanonicalPBRGaussianState:
    """Stateful 3D canonical PBR human avatar anchored to subdivided rig vertices."""

    local_offsets: torch.Tensor   # (N_g, 3) in parent vertex (T, B, N) frame
    local_rot_quat: torch.Tensor  # (N_g, 4) unit quaternion in parent frame
    scales: torch.Tensor          # (N_g, 3) positive scales
    opacities: torch.Tensor       # (N_g, 1) in [0, 1]
    albedo: torch.Tensor          # (N_g, 3) linear diffuse albedo in [0.01, 0.99]
    roughness: torch.Tensor       # (N_g, 1) in [0.08, 1.0]
    metallic: torch.Tensor        # (N_g, 1) in [0, 1]
    ao: torch.Tensor              # (N_g, 1) ambient occlusion in [0.15, 1.0]
    normal_local: torch.Tensor    # (N_g, 3) unit normal in parent vertex (T, B, N) frame
    parent_vidx: torch.Tensor     # (N_g,) long indices into rig vertices
    is_surface: torch.Tensor      # (N_g,) bool mask (surface vs offset/cloth)


class CanonicalHumanGSDecoder(nn.Module):
    """2-stage decoder:
    Stage 1 (decode_geometry): vertex back-projection -> 3D offsets, rotation, scale, opacity.
    Stage 2 (decode_pbr): displaced-Gaussian back-projection -> linear albedo, roughness, metallic, AO, normal.
    """

    def __init__(self, feat_dim: int = 64, hidden_dim: int = 128, num_offset_gaussians: int = 1):
        super().__init__()
        self.num_offset = num_offset_gaussians
        self.total_per_vertex = 1 + num_offset_gaussians

        # Stage 1 input: agg_feat(C) + agg_rgb(3) + best_rgb(3) + agg_rgb_std(3) + normal(3) + vis(1)
        geom_in_dim = feat_dim + 13
        self.geom_mlp = nn.Sequential(
            nn.Linear(geom_in_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.geom_ctx = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden_dim),
        )
        # Per-Gaussian geometry: offset(3) + rot_quat(4) + scale_raw(3) + opacity_raw(1) = 11
        self.geom_head = nn.Linear(hidden_dim, self.total_per_vertex * 11)
        nn.init.zeros_(self.geom_head.weight)
        nn.init.zeros_(self.geom_head.bias)

        # Stage 2 input: disp_feat(C) + disp_agg_rgb(3) + disp_best_rgb(3) + disp_rgb_std(3) + disp_vis(1) + h_geom(H) + is_surf(1)
        pbr_in_dim = feat_dim + hidden_dim + 11
        self.pbr_mlp = nn.Sequential(
            nn.Linear(pbr_in_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(inplace=True),
        )
        # PBR output: d_albedo(3) + roughness_raw(1) + metallic_raw(1) + ao_raw(1) + d_normal(3) = 9
        self.pbr_head = nn.Linear(hidden_dim // 2, 9)
        nn.init.zeros_(self.pbr_head.weight)
        nn.init.zeros_(self.pbr_head.bias)

    def decode_geometry(
        self,
        agg_feat: torch.Tensor,
        agg_rgb: torch.Tensor,
        best_rgb: torch.Tensor,
        agg_rgb_std: torch.Tensor,
        normals: torch.Tensor,
        vis_score: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage 1: predict displaced Gaussian geometry in parent vertex local (T, B, N) frames."""
        N_v = agg_feat.shape[0]
        device = agg_feat.device

        x = torch.cat([
            agg_feat,
            agg_rgb,
            best_rgb,
            agg_rgb_std,
            normals,
            vis_score.clamp(max=5.0) / 5.0,
        ], dim=-1)
        h = self.geom_mlp(x)
        h_global = h.mean(dim=0, keepdim=True).expand_as(h)
        h_geom = self.geom_ctx(torch.cat([h, h_global], dim=-1))  # (N_v, H)

        raw = self.geom_head(h_geom).view(N_v, self.total_per_vertex, 11)

        # Surface Gaussian (index 0): tight normal offset (±2 cm)
        surf_off = 0.02 * torch.tanh(raw[:, 0:1, 0:3])
        # Offset Gaussians (index 1..K): larger range (±12 cm) for loose shirts & hair buns
        if self.num_offset > 0:
            cloth_off = 0.12 * torch.tanh(raw[:, 1:, 0:3])
            offsets = torch.cat([surf_off, cloth_off], dim=1)
        else:
            offsets = surf_off

        id_q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).view(1, 1, 4)
        rot_quat = F.normalize(id_q + 0.5 * raw[:, :, 3:7], dim=-1)

        # Scale biases matching subdivided 27.5k-vertex mesh (~7.6 mm edge spacing)
        scale_bias = torch.full((1, self.total_per_vertex, 3), -4.8, device=device)
        scale_bias[0, 0, 0] = -4.9
        scale_bias[0, 0, 1] = -4.9
        scale_bias[0, 0, 2] = -5.8  # thin surfel along local normal z
        scales = torch.exp(raw[:, :, 7:10].clamp(-1.2, 1.8) + scale_bias)

        # Higher opacity init (surface +2.0 ≈ 0.88, cloth 0.0 ≈ 0.50) to prevent dead-Gaussian collapse
        op_bias = torch.zeros((1, self.total_per_vertex, 1), device=device)
        op_bias[0, 0, 0] = 2.0
        opacities = torch.sigmoid(raw[:, :, 10:11] + op_bias)

        parent_vidx = torch.arange(N_v, device=device).unsqueeze(1).expand(N_v, self.total_per_vertex).reshape(-1)
        is_surf = torch.zeros(N_v, self.total_per_vertex, dtype=torch.bool, device=device)
        is_surf[:, 0] = True

        return (
            offsets.reshape(-1, 3),
            rot_quat.reshape(-1, 4),
            scales.reshape(-1, 3),
            opacities.reshape(-1, 1),
            parent_vidx,
            is_surf.reshape(-1),
            h_geom,
        )

    def decode_pbr(
        self,
        local_offsets: torch.Tensor,
        local_rot_quat: torch.Tensor,
        scales: torch.Tensor,
        opacities: torch.Tensor,
        parent_vidx: torch.Tensor,
        is_surface: torch.Tensor,
        h_geom: torch.Tensor,
        disp_feat: torch.Tensor,
        disp_agg_rgb: torch.Tensor,
        disp_best_rgb: torch.Tensor,
        disp_rgb_std: torch.Tensor,
        disp_vis: torch.Tensor,
    ) -> CanonicalPBRGaussianState:
        """Stage 2: predict intrinsic linear PBR attributes at displaced 3D Gaussian positions."""
        h_exp = h_geom[parent_vidx]
        x = torch.cat([
            disp_feat,
            disp_agg_rgb,
            disp_best_rgb,
            disp_rgb_std,
            disp_vis.clamp(max=5.0) / 5.0,
            h_exp,
            is_surface.float().unsqueeze(-1),
        ], dim=-1)
        raw = self.pbr_head(self.pbr_mlp(x))

        # Initialize linear albedo directly from sharpest top-1 best-view RGB (sRGB -> linear)
        best_rgb_lin = disp_best_rgb.clamp(1e-4, 1.0).pow(2.2)
        albedo = (best_rgb_lin + 0.35 * torch.tanh(raw[:, 0:3])).clamp(0.01, 0.99)
        roughness = 0.08 + 0.92 * torch.sigmoid(raw[:, 3:4] + 0.8)   # ~0.71 init (fabric/skin)
        metallic = torch.sigmoid(raw[:, 4:5] - 3.0)                  # ~0.047 init
        ao = 0.25 + 0.75 * torch.sigmoid(raw[:, 5:6] + 1.8)          # ~0.89 init

        base_n = torch.tensor([0.0, 0.0, 1.0], device=raw.device, dtype=raw.dtype).unsqueeze(0)
        normal_local = F.normalize(base_n + 0.35 * torch.tanh(raw[:, 6:9]), dim=-1, eps=1e-6)

        return CanonicalPBRGaussianState(
            local_offsets=local_offsets,
            local_rot_quat=local_rot_quat,
            scales=scales,
            opacities=opacities,
            albedo=albedo,
            roughness=roughness,
            metallic=metallic,
            ao=ao,
            normal_local=normal_local,
            parent_vidx=parent_vidx,
            is_surface=is_surface,
        )
