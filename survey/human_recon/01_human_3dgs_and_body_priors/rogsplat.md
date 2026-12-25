# RoGSplat: Learning Robust Generalizable Human Gaussian Splatting from Sparse Multi-View Images

- **Venue / Year:** CVPR 2025
- **Topic:** Human 01 — Generalizable Multi-View Human 3DGS
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A feed-forward sparse-view human 3DGS framework built for **very wide camera baselines** (e.g., 4 cameras with minimal overlap), lifting SMPL vertices into 3D prior points fused with both pixel-level and voxel-level multi-view features.

## Core Idea & Architecture
- **Wide-Baseline Robustness:** Traditional stereo-based methods (like GPS-Gaussian) collapse when only 4 cameras surround a human with minimal view overlap.
- **Dual Pixel + Voxel Feature Fusion:** Uses SMPL vertices as reliable 3D prior anchor points, sampling fine 2D pixel-aligned features from visible views alongside 3D voxel-level context to handle occluded regions cleanly.
- **Single-Pass Generalization:** Directly decodes high-fidelity 3D Gaussians without per-subject fine-tuning.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Zero-shot inference on unseen humans and poses. |
| **Real-Time** | Fast feed-forward | Single-pass reconstruction + real-time 3DGS rendering. |
| **Multi-View** | **Yes (very sparse)** | Excels with as few as 4 widely spaced cameras. |
| **Depth-Free** | Yes | Uses SMPL prior + pixel/voxel feature lifting instead of depth sensors or stereo matching. |
| **Dynamic 3DGS Tracking** | Partial | Per-frame reconstruction by default, though SMPL-anchored priors support tracking if driven canonically. |
| **Human Subject** | **Yes** | Purpose-built for sparse-view humans. |

## Strengths & Limitations
- **Strengths:** Solves the 4-camera minimal-overlap failure mode robustly without depth maps.
- **Limitations:** Still requires calibrated camera poses and per-frame SMPL input; does not natively enforce temporal Gaussian identity across frames.

## Relevance to `3dgs_track`
Its **dual pixel-level + voxel-level feature fusion** on sparse wide-baseline rigs is directly applicable to our multi-angle human capture setup (e.g., 4–6 cameras).
