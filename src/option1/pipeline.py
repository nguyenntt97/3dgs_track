"""Unified Option 1 v2 pipeline: ResNet34-FPN + 1x Subdivision + 2-Stage PBR HumanGS + EnvLight Relighting."""

from __future__ import annotations

from typing import Dict, Iterator, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .canonical_humangs import CanonicalHumanGSDecoder, CanonicalPBRGaussianState
from .feature_backproj import MultiScaleFPNEncoder, backproject_points_to_views
from .pbr_relight import EnvLight, pbr_shade
from .rade_renderer import render_gaussians
from .residual_updater import Sparse3DResidualHead
from .rig_skinning import compute_vertex_frames, skin_canonical_gaussians, subdivide_mesh


class Option1Human4DGSPipeline(nn.Module):
    """End-to-end Option 1 v2 stateful, environment-relightable 3D human 4DGS architecture."""

    def __init__(
        self,
        feat_dim: int = 64,
        hidden_dim: int = 128,
        num_offset_gaussians: int = 1,
        subdivide: bool = True,
    ):
        super().__init__()
        self.subdivide = subdivide
        self.encoder = MultiScaleFPNEncoder(out_dim=feat_dim)
        self.canon_decoder = CanonicalHumanGSDecoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            num_offset_gaussians=num_offset_gaussians,
        )
        self.residual_head = Sparse3DResidualHead(feat_dim=feat_dim, hidden_dim=64)
        self.env_light = EnvLight(height=32, width=64, feat_dim=feat_dim)

    def backbone_params(self) -> Iterator[nn.Parameter]:
        return self.encoder.backbone_params()

    def head_params(self) -> Iterator[nn.Parameter]:
        yield from self.encoder.head_params()
        for mod in (self.canon_decoder, self.residual_head, self.env_light):
            for p in mod.parameters():
                if p.requires_grad:
                    yield p

    def _prep_mesh(self, vertices: torch.Tensor, faces: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.subdivide:
            return subdivide_mesh(vertices, faces)
        return vertices, faces

    def init_canonical(
        self,
        images0: torch.Tensor,
        K: torch.Tensor,
        w2c: torch.Tensor,
        vertices0: torch.Tensor,
        faces: torch.Tensor,
        masks0: torch.Tensor | None = None,
    ) -> CanonicalPBRGaussianState:
        """One-time t=0 2-stage canonical PBR 3DGS avatar initialization."""
        v0, f0 = self._prep_mesh(vertices0, faces)
        frames0, normals0 = compute_vertex_frames(v0, f0)
        feat_maps0 = self.encoder(images0)

        # Stage 1: vertex back-projection -> displaced geometry
        agg_feat, agg_rgb, best_rgb, agg_std, vis = backproject_points_to_views(
            points_world=v0,
            normals_world=normals0,
            images=images0,
            feat_maps=feat_maps0,
            K=K,
            w2c=w2c,
            masks=masks0,
        )
        local_off, local_rot, scales, opacities, parent_vidx, is_surf, h_geom = self.canon_decoder.decode_geometry(
            agg_feat, agg_rgb, best_rgb, agg_std, normals0, vis
        )

        # Stage 2: re-project displaced 3D Gaussian positions for crisp cloth/hair PBR sampling
        xyz_disp, _ = skin_canonical_gaussians(local_off, local_rot, parent_vidx, v0, frames0)
        disp_normals = normals0[parent_vidx]
        d_feat, d_agg_rgb, d_best_rgb, d_std, d_vis = backproject_points_to_views(
            points_world=xyz_disp,
            normals_world=disp_normals,
            images=images0,
            feat_maps=feat_maps0,
            K=K,
            w2c=w2c,
            masks=masks0,
        )
        return self.canon_decoder.decode_pbr(
            local_offsets=local_off,
            local_rot_quat=local_rot,
            scales=scales,
            opacities=opacities,
            parent_vidx=parent_vidx,
            is_surface=is_surf,
            h_geom=h_geom,
            disp_feat=d_feat,
            disp_agg_rgb=d_agg_rgb,
            disp_best_rgb=d_best_rgb,
            disp_rgb_std=d_std,
            disp_vis=d_vis,
        )

    def forward_live(
        self,
        canon: CanonicalPBRGaussianState,
        target_vertices: torch.Tensor,
        faces: torch.Tensor,
        live_images: torch.Tensor,
        K: torch.Tensor,
        w2c: torch.Tensor,
        live_masks: torch.Tensor | None = None,
        use_residual: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Real-time t>0 forward pass: subdivide + LBS + optional intrinsic PBR residual update."""
        vt, ft = self._prep_mesh(target_vertices, faces)
        target_frames, _ = compute_vertex_frames(vt, ft)
        xyz_lbs, rot_lbs = skin_canonical_gaussians(
            canon_local_offsets=canon.local_offsets,
            canon_local_rot_quat=canon.local_rot_quat,
            parent_vertex_idx=canon.parent_vidx,
            target_vertices=vt,
            target_frames=target_frames,
        )
        if not use_residual:
            parent_R = target_frames[canon.parent_vidx]
            normals_world = F.normalize(
                torch.bmm(parent_R, canon.normal_local.unsqueeze(-1)).squeeze(-1),
                dim=-1, eps=1e-6,
            )
            return {
                "means3D": xyz_lbs,
                "rotations": rot_lbs,
                "scales": canon.scales,
                "opacities": canon.opacities,
                "albedo": canon.albedo,
                "roughness": canon.roughness,
                "metallic": canon.metallic,
                "ao": canon.ao,
                "normals_world": normals_world,
                "normal_local": canon.normal_local,
                "d_xyz": torch.zeros_like(xyz_lbs),
                "surf_offsets": canon.local_offsets[canon.is_surface],
                "live_global_feat": None,
            }

        live_feat_maps = self.encoder(live_images)
        return self.residual_head(
            xyz_lbs=xyz_lbs,
            rot_lbs=rot_lbs,
            canon=canon,
            target_frames=target_frames,
            live_images=live_images,
            live_feat_maps=live_feat_maps,
            K=K,
            w2c=w2c,
            masks=live_masks,
        )

    def prepare_env(
        self,
        global_feat: torch.Tensor | None = None,
        env_override: torch.Tensor | None = None,
    ):
        """Compute HDR env map, SH diffuse irradiance, and specular mips once per frame/env."""
        env_map = self.env_light.get_env_map(global_feat=global_feat, env_override=env_override)
        sh_irrad = self.env_light.compute_sh_irradiance(env_map)
        spec_mips = self.env_light.build_mips(env_map)
        return env_map, sh_irrad, spec_mips

    def shade_for_view(
        self,
        gs: Dict[str, torch.Tensor],
        w2c_view: torch.Tensor,
        env_override: torch.Tensor | None = None,
        env_cache=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shade Gaussians via split-sum PBR for a specific camera view and environment."""
        if env_cache is None:
            env_map, sh_irrad, spec_mips = self.prepare_env(
                global_feat=gs.get("live_global_feat"),
                env_override=env_override,
            )
        else:
            env_map, sh_irrad, spec_mips = env_cache

        campos = torch.linalg.inv(w2c_view)[:3, 3]
        colors = pbr_shade(
            xyz_world=gs["means3D"],
            normals_world=gs["normals_world"],
            albedo=gs["albedo"],
            roughness=gs["roughness"],
            metallic=gs["metallic"],
            ao=gs["ao"],
            campos=campos,
            env_map=env_map,
            sh_irrad=sh_irrad,
            spec_mips=spec_mips,
        )
        return colors, env_map, sh_irrad

    def render_intrinsic_maps(
        self,
        gs: Dict[str, torch.Tensor],
        K: torch.Tensor,
        w2c: torch.Tensor,
        width: int,
        height: int,
    ) -> Dict[str, torch.Tensor]:
        """Render albedo (sRGB), world normals, and AO*roughness intrinsic decomposition maps."""
        alb_srgb = gs["albedo"].clamp(1e-6, 1.0).pow(1.0 / 2.2)
        norm_vis = (0.5 * gs["normals_world"] + 0.5).clamp(0.0, 1.0)
        ao_rough = (gs["ao"] * gs["roughness"]).clamp(0.0, 1.0).expand(-1, 3)

        out_alb = render_gaussians(gs["means3D"], gs["scales"], gs["rotations"], gs["opacities"], None, K, w2c, width, height, colors_precomp=alb_srgb)
        out_nrm = render_gaussians(gs["means3D"], gs["scales"], gs["rotations"], gs["opacities"], None, K, w2c, width, height, colors_precomp=norm_vis)
        out_aor = render_gaussians(gs["means3D"], gs["scales"], gs["rotations"], gs["opacities"], None, K, w2c, width, height, colors_precomp=ao_rough)
        return {
            "albedo": out_alb["render"],
            "normal": out_nrm["render"],
            "ao_rough": out_aor["render"],
        }
