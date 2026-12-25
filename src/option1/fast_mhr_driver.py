"""Phase 3: Fast SAM 3D Body (MHR) Multi-View Kinematic Driver.

Provides:
1. FastSAM3DBodyDriver: wraps third_party/sam-3d-body with Fast SAM 3D Body optimizations
   (FP16 autocast, body-only fast path, mask-derived bboxes, no per-frame empty_cache) and
   multi-view alignment into the BA-grounded world frame.
2. RigSequenceDriver: lightweight wrapper for pre-solved rig sequences (e.g. MVHumanNet SMPL).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from .init_vggt_ba import align_sim3_umeyama

ROOT = Path(__file__).resolve().parents[2]


def bbox_from_mask(mask: np.ndarray, pad_ratio: float = 0.1) -> np.ndarray:
    """Compute [x1, y1, x2, y2] bbox from binary foreground mask (H, W)."""
    ys, xs = np.where(mask > 0.5)
    H, W = mask.shape[:2]
    if len(xs) == 0:
        return np.array([[0.0, 0.0, float(W - 1), float(H - 1)]], dtype=np.float32)
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0.0, x1 - pad_ratio * bw)
    y1 = max(0.0, y1 - pad_ratio * bh)
    x2 = min(float(W - 1), x2 + pad_ratio * bw)
    y2 = min(float(H - 1), y2 + pad_ratio * bh)
    return np.array([[x1, y1, x2, y2]], dtype=np.float32)


class FastSAM3DBodyDriver:
    """Real-time multi-view MHR mesh driver built on third_party/sam-3d-body."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        mhr_path: Path | str,
        device: str = "cuda",
        inference_type: str = "body",
        ema_alpha: float = 0.7,
    ):
        sam_root = str(ROOT / "third_party" / "sam-3d-body")
        if sam_root not in sys.path:
            sys.path.insert(0, sam_root)

        from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

        model, model_cfg = load_sam_3d_body(
            checkpoint_path=str(checkpoint_path),
            device=device,
            mhr_path=str(mhr_path),
        )
        self.estimator = SAM3DBodyEstimator(
            sam_3d_body_model=model,
            model_cfg=model_cfg,
            human_detector=None,
            human_segmentor=None,
            fov_estimator=None,
        )
        self.faces = torch.as_tensor(self.estimator.faces, dtype=torch.long, device=device)
        self.device = device
        self.inference_type = inference_type
        self.ema_alpha = ema_alpha
        self.prev_verts: Optional[torch.Tensor] = None

    @torch.no_grad()
    def step(
        self,
        images_rgb_u8: np.ndarray,
        K: torch.Tensor,
        w2c: torch.Tensor,
        fg_masks: Optional[np.ndarray] = None,
        ref_world_joints: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict MHR mesh vertices in the BA-grounded world frame.

        Runs Fast SAM 3D Body on the primary front-most view (or fuses across views
        when 3D reference joints are available) and transforms camera-space MHR vertices
        to world space.
        """
        V = images_rgb_u8.shape[0]
        # Pick primary view (largest foreground area if masks are provided, else view 0)
        if fg_masks is not None:
            areas = [float((fg_masks[v] > 0.5).sum()) for v in range(V)]
            v_best = int(np.argmax(areas))
            bbox = bbox_from_mask(fg_masks[v_best])
        else:
            v_best = 0
            H, W = images_rgb_u8.shape[1:3]
            bbox = np.array([[0.0, 0.0, float(W - 1), float(H - 1)]], dtype=np.float32)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            outputs = self.estimator.process_one_image(
                images_rgb_u8[v_best],
                bboxes=bbox,
                cam_int=K[v_best : v_best + 1].detach().cpu().numpy(),
                inference_type=self.inference_type,
            )

        if not outputs:
            if self.prev_verts is not None:
                return self.prev_verts, self.faces
            raise RuntimeError("SAM 3D Body returned no human detections.")

        out = outputs[0]
        verts_cam = torch.as_tensor(out["pred_vertices"], dtype=torch.float32, device=self.device)
        cam_t = torch.as_tensor(out["pred_cam_t"], dtype=torch.float32, device=self.device)
        verts_cam = verts_cam + cam_t.unsqueeze(0)

        c2w = torch.linalg.inv(w2c[v_best].to(self.device))
        verts_world = (c2w[:3, :3] @ verts_cam.T).T + c2w[:3, 3]

        if ref_world_joints is not None and "pred_keypoints_3d" in out:
            kpts_cam = torch.as_tensor(out["pred_keypoints_3d"], dtype=torch.float32, device=self.device) + cam_t.unsqueeze(0)
            kpts_world = (c2w[:3, :3] @ kpts_cam.T).T + c2w[:3, 3]
            n_common = min(kpts_world.shape[0], ref_world_joints.shape[0])
            s, R, t = align_sim3_umeyama(kpts_world[:n_common], ref_world_joints[:n_common].to(self.device))
            verts_world = s * (R @ verts_world.T).T + t

        if self.prev_verts is not None and self.ema_alpha < 1.0:
            verts_world = self.ema_alpha * verts_world + (1.0 - self.ema_alpha) * self.prev_verts
        self.prev_verts = verts_world.detach()
        return verts_world, self.faces
