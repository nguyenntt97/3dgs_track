"""Pretrained ResNet34-FPN encoder with frozen BN stats and sharp z-buffered back-projection."""

from __future__ import annotations

from typing import Iterator, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class MultiScaleFPNEncoder(nn.Module):
    """Pretrained ResNet34-FPN encoder with RGB detail skip and frozen BatchNorm statistics."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        resnet = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1  # 64, 1/4
        self.layer2 = resnet.layer2  # 128, 1/8
        self.layer3 = resnet.layer3  # 256, 1/16

        # ImageNet normalization buffers
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        # FPN lateral projections
        self.lat3 = nn.Conv2d(256, out_dim, 1)
        self.lat2 = nn.Conv2d(128, out_dim, 1)
        self.lat1 = nn.Conv2d(64, out_dim, 1)
        self.lat0 = nn.Conv2d(64, out_dim, 1)

        # Shallow RGB detail stem at 1/2 resolution so crisp cloth edges survive
        self.rgb_detail = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, out_dim, 3, stride=1, padding=1),
            nn.SiLU(inplace=True),
        )
        self.smooth = nn.Sequential(
            nn.Conv2d(out_dim * 2, out_dim, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, 3, padding=1),
        )
        self.out_dim = out_dim
        self._freeze_backbone_bn()

    def _freeze_backbone_bn(self) -> None:
        for mod in (self.bn1, self.layer1, self.layer2, self.layer3):
            for m in mod.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
                    for p in m.parameters():
                        p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep ResNet BatchNorm stats frozen even during training on single-scene batches
        self._freeze_backbone_bn()
        return self

    def backbone_params(self) -> Iterator[nn.Parameter]:
        for mod in (self.conv1, self.layer1, self.layer2, self.layer3):
            for p in mod.parameters():
                if p.requires_grad:
                    yield p

    def head_params(self) -> Iterator[nn.Parameter]:
        for mod in (self.lat3, self.lat2, self.lat1, self.lat0, self.rgb_detail, self.smooth):
            for p in mod.parameters():
                if p.requires_grad:
                    yield p

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode (V, 3, H, W) [0, 1] images -> smooth detail-preserving feature map (V, out_dim, H/2, W/2)."""
        x_norm = (images - self.img_mean) / self.img_std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
            c0 = self.relu(self.bn1(self.conv1(x_norm)))  # 64, 1/2
            c1 = self.layer1(self.maxpool(c0))            # 64, 1/4
            c2 = self.layer2(c1)                          # 128, 1/8
            c3 = self.layer3(c2)                          # 256, 1/16

        c0, c1, c2, c3 = c0.float(), c1.float(), c2.float(), c3.float()

        p3 = self.lat3(c3)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        p0 = self.lat0(c0) + F.interpolate(p1, size=c0.shape[-2:], mode="bilinear", align_corners=False)

        det = self.rgb_detail(images)
        if det.shape[-2:] != p0.shape[-2:]:
            det = F.interpolate(det, size=p0.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth(torch.cat([p0, det], dim=1))


def backproject_points_to_views(
    points_world: torch.Tensor,
    normals_world: torch.Tensor,
    images: torch.Tensor,
    feat_maps: torch.Tensor,
    K: torch.Tensor,
    w2c: torch.Tensor,
    masks: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project 3D points into V views with tightened coarse z-buffer culling,
    sharpened cos_ang^4 view weighting, and top-1 best-view RGB sampling.

    Returns:
        agg_feat: (N, C)
        agg_rgb: (N, 3) weighted mean RGB
        best_rgb: (N, 3) sharpest top-1 visible-view RGB (eliminates parallax blur)
        agg_rgb_std: (N, 3) weighted RGB std across views
        vis_score: (N, 1) total visibility weight
    """
    V, _, H, W = images.shape
    device = points_world.device

    R = w2c[:, :3, :3]
    t = w2c[:, :3, 3]
    Xc = torch.einsum("vij,nj->vni", R, points_world) + t.unsqueeze(1)
    z_raw = Xc[..., 2]
    z = z_raw.clamp(min=1e-4)

    fx = K[:, 0, 0].unsqueeze(1)
    fy = K[:, 1, 1].unsqueeze(1)
    cx = K[:, 0, 2].unsqueeze(1)
    cy = K[:, 1, 2].unsqueeze(1)
    u = fx * (Xc[..., 0] / z) + cx
    v = fy * (Xc[..., 1] / z) + cy

    gx = 2.0 * (u / max(W - 1, 1)) - 1.0
    gy = 2.0 * (v / max(H - 1, 1)) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)  # (V, N, 1, 2)

    in_bounds = (z_raw > 0.05) & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)

    # Tightened GPU coarse z-buffer check for self-occlusion culling (0.06 m tolerance)
    Hz = max(1, H // 4)
    Wz = max(1, W // 4)
    uz = (u * (float(Wz) / float(W))).long().clamp(0, Wz - 1)
    vz = (v * (float(Hz) / float(H))).long().clamp(0, Hz - 1)
    lin_idx = vz * Wz + uz  # (V, N)
    z_for_buf = torch.where(in_bounds, z_raw, torch.full_like(z_raw, 1e6))
    zbuf_flat = torch.full((V, Hz * Wz), 1e6, device=device, dtype=z_raw.dtype)
    zbuf_flat.scatter_reduce_(1, lin_idx, z_for_buf, reduce="amin", include_self=True)
    zbuf = zbuf_flat.view(V, 1, Hz, Wz)
    zbuf_smooth = -F.max_pool2d(-zbuf, kernel_size=3, stride=1, padding=1)
    z_front = zbuf_smooth.view(V, Hz * Wz).gather(1, lin_idx)
    is_vis = in_bounds & (z_raw <= z_front + 0.06)

    # Sharpened viewing-angle weight: cos_ang^4 suppresses wide-angle grazing blur
    c2w_t = torch.linalg.inv(w2c)[:, :3, 3]  # (V, 3)
    view_dir = F.normalize(c2w_t.unsqueeze(1) - points_world.unsqueeze(0), dim=-1)
    cos_ang = (view_dir * normals_world.unsqueeze(0)).sum(dim=-1)  # (V, N)
    ang_w = cos_ang.clamp(min=0.0).pow(4) * (cos_ang > 0.1).float()

    sampled_feat = F.grid_sample(feat_maps, grid, mode="bilinear", align_corners=True).squeeze(-1).permute(0, 2, 1)  # (V, N, C)
    sampled_rgb = F.grid_sample(images, grid, mode="bilinear", align_corners=True).squeeze(-1).permute(0, 2, 1)       # (V, N, 3)

    weights = ang_w * is_vis.float()
    if masks is not None:
        sampled_msk = F.grid_sample(masks, grid, mode="bilinear", align_corners=True).squeeze(1).squeeze(-1)  # (V, N)
        msk_hard = (sampled_msk > 0.5).float() * sampled_msk
        fb_msk_w = 0.05 + 0.95 * sampled_msk
        weights = weights * msk_hard
    else:
        fb_msk_w = None

    raw_w_sum = weights.sum(dim=0, keepdim=True)  # (1, N)
    low_vis = raw_w_sum < 1e-5
    if low_vis.any():
        fb_w = (cos_ang.clamp(min=0.0) + 1e-3) * in_bounds.float()
        if fb_msk_w is not None:
            fb_w = fb_w * fb_msk_w
        weights = torch.where(low_vis.expand_as(weights), fb_w, weights)

    w_sum = weights.sum(dim=0, keepdim=True).clamp(min=1e-6)  # (1, N)
    w_norm = (weights / w_sum).unsqueeze(-1)                  # (V, N, 1)

    agg_feat = (sampled_feat * w_norm).sum(dim=0)             # (N, C)
    agg_rgb = (sampled_rgb * w_norm).sum(dim=0)               # (N, 3)
    rgb_var = (w_norm * (sampled_rgb - agg_rgb.unsqueeze(0)).pow(2)).sum(dim=0)
    agg_rgb_std = torch.sqrt(rgb_var.clamp(min=1e-8))         # (N, 3)

    # Top-1 sharpest best-view RGB (no multi-view parallax averaging blur)
    best_v = weights.argmax(dim=0)  # (N,)
    n_idx = torch.arange(points_world.shape[0], device=device)
    best_rgb = sampled_rgb[best_v, n_idx]  # (N, 3)

    vis_score = raw_w_sum.squeeze(0).unsqueeze(-1)            # (N, 1)
    return agg_feat, agg_rgb, best_rgb, agg_rgb_std, vis_score
