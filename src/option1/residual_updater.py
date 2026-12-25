"""Phase 4: Live Sparse 3D Residual Head in Intrinsic PBR Space."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .canonical_humangs import CanonicalPBRGaussianState
from .feature_backproj import backproject_points_to_views
from .rig_skinning import quat_mul


class Sparse3DResidualHead(nn.Module):
    """Predicts lightweight intrinsic PBR & geometry residuals from live multi-view FPN features.

    Operates on albedo/normal/AO/position rather than baked RGB so relighting under any
    environment map remains physically consistent as the human moves.
    """

    def __init__(self, feat_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        # Input: live_feat(C) + live_agg_rgb(3) + live_best_rgb(3) + live_rgb_std(3) + canon_albedo(3) + is_surface(1) + vis(1)
        in_dim = feat_dim + 14
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            # d_xyz(3) + d_rot(4) + d_albedo(3) + d_normal(3) + d_ao(1) + d_opacity(1) = 15
            nn.Linear(hidden_dim, 15),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        xyz_lbs: torch.Tensor,
        rot_lbs: torch.Tensor,
        canon: CanonicalPBRGaussianState,
        target_frames: torch.Tensor,
        live_images: torch.Tensor,
        live_feat_maps: torch.Tensor,
        K: torch.Tensor,
        w2c: torch.Tensor,
        masks: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        # Rotate canonical local normals by parent vertex frames for view weighting
        parent_R = target_frames[canon.parent_vidx]  # (N_g, 3, 3)
        base_normals_world = F.normalize(
            torch.bmm(parent_R, canon.normal_local.unsqueeze(-1)).squeeze(-1),
            dim=-1, eps=1e-6,
        )

        live_feat, live_agg_rgb, live_best_rgb, live_rgb_std, vis = backproject_points_to_views(
            points_world=xyz_lbs,
            normals_world=base_normals_world,
            images=live_images,
            feat_maps=live_feat_maps,
            K=K,
            w2c=w2c,
            masks=masks,
        )
        x = torch.cat([
            live_feat,
            live_agg_rgb,
            live_best_rgb,
            live_rgb_std,
            canon.albedo,
            canon.is_surface.float().unsqueeze(-1),
            vis.clamp(max=5.0) / 5.0,
        ], dim=-1)

        res = self.mlp(x)
        max_disp = torch.where(canon.is_surface, 0.01, 0.04).unsqueeze(-1)
        d_xyz = max_disp * torch.tanh(res[:, 0:3])

        id_q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=rot_lbs.device, dtype=rot_lbs.dtype).unsqueeze(0)
        d_rot = F.normalize(id_q + 0.2 * torch.tanh(res[:, 3:7]), dim=-1)
        rot_final = F.normalize(quat_mul(rot_lbs, d_rot), dim=-1)

        # Keep albedo residual small so novel env relighting obeys canonical reflectance
        d_albedo = 0.18 * torch.tanh(res[:, 7:10])
        albedo_final = (canon.albedo + d_albedo).clamp(0.01, 0.99)

        normal_local_final = F.normalize(canon.normal_local + 0.25 * torch.tanh(res[:, 10:13]), dim=-1, eps=1e-6)
        normals_world = F.normalize(
            torch.bmm(parent_R, normal_local_final.unsqueeze(-1)).squeeze(-1),
            dim=-1, eps=1e-6,
        )

        d_ao = 0.5 * torch.tanh(res[:, 13:14])
        ao_final = (canon.ao + d_ao).clamp(0.25, 1.0)
        opacities_final = torch.sigmoid(torch.logit(canon.opacities.clamp(1e-4, 1.0 - 1e-4)) + res[:, 14:15])

        return {
            "means3D": xyz_lbs + d_xyz,
            "rotations": rot_final,
            "scales": canon.scales,
            "opacities": opacities_final,
            "albedo": albedo_final,
            "roughness": canon.roughness,
            "metallic": canon.metallic,
            "ao": ao_final,
            "normals_world": normals_world,
            "normal_local": normal_local_final,
            "d_xyz": d_xyz,
            "surf_offsets": canon.local_offsets[canon.is_surface],
            "live_global_feat": live_feat_maps.mean(dim=(0, 2, 3)),
        }
