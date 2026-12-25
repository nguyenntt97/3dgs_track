# AnySplat: Feed-Forward 3D Gaussian Splatting from Unconstrained Views

- **Venue / Year:** SIGGRAPH Asia 2025 / ACM Transactions on Graphics (Shanghai AI Lab, CUHK, USTC)
- **Topic:** Scene 03 — Feed-Forward 3D/4D Gaussian Splatting
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A single-pass feed-forward network that jointly predicts camera intrinsics, extrinsics, and voxel-merged 3D Gaussian Splats from unconstrained, uncalibrated multi-view RGB images (sparse or dense).

## Core Idea & Architecture
- **Pose-Free Multi-View Input:** Built on a VGGT-style geometry transformer backbone that accepts an arbitrary number of uncalibrated images without COLMAP or depth maps.
- **Joint Camera + 3DGS Decoding:** Predicts camera parameters and pixel-aligned 3D Gaussian attributes simultaneously in a canonical world frame.
- **Duplicate Suppression (Voxelization):** Merges redundant multi-view Gaussians in 3D voxel space so overlapping cameras do not produce "double-shell" splat artifacts or explode primitive counts.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Generalizes to unseen scenes and arbitrary view counts. |
| **Real-Time** | Fast init | Single forward pass (~sub-second to seconds depending on view count); >100 FPS rendering. |
| **Multi-View** | Yes | Explicitly designed for unconstrained sparse or dense multi-view RGB. |
| **Depth-Free** | Yes | RGB-only input; no depth sensors or external depth estimators. |
| **Dynamic 3DGS Tracking** | No | Static scenes only (no motion or temporal tracking head). |
| **Human Subject** | Partial | Can initialize a static frame-$t=0$ human splat cleanly, but cannot track motion alone. |

## Strengths & Limitations
- **Strengths:** Solves the multi-view duplicate-Gaussian problem cleanly; completely uncalibrated RGB-only 3DGS.
- **Limitations:** Strictly static; requires a temporal tracking/deformation module for moving humans.

## Relevance to `3dgs_track`
Excellent blueprint for **frame-$t=0$ multi-view Gaussian initialization** (replacing COLMAP + per-scene 3DGS warm-up) before handing off to a live tracker (Options 1 & 3).
