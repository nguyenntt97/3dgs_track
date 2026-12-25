# HumanGS: Real-Time Human Reconstruction and Animation using Feed-Forward Gaussian Splatting

- **Venue / Year:** arXiv April 2026 (IIIT Hyderabad & IISER Thiruvananthapuram — Chatterjee, Laskar, Jawahar)
- **Topic:** Human 01 — Generalizable Multi-View Human 3DGS
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A streamlined, **depth-free** feed-forward transformer that reconstructs canonical 3D Gaussians from sparse multi-view RGB + SMPL-X poses in a single pass and animates them at **up to 60 FPS** via Linear Blend Skinning with **zero repeated network inference**.

## Core Idea & Architecture
- **No Depth, No UV Unwrapping, No Per-Frame Network Calls:** Unlike *GPS-Gaussian* (stereo depth), *GHG* (UV maps), or *HumanRAM* (repeated cross-attention per target pose), HumanGS uses direct **geometric back-projection** to associate SMPL-X vertices with multi-scale RGB image features.
- **Dual-Type Canonical Gaussians per Vertex:** A lightweight transformer + MLP decodes each vertex into:
  1. One **surface-regularized Gaussian** anchored to the body manifold, plus
  2. A small set of **unconstrained offset Gaussians** to represent hair and loose clothing.
- **Zero-Inference Real-Time Driving:** Once the canonical Gaussians are predicted in a single forward pass, novel poses are animated purely via standard **LBS + 3DGS rasterization**—cutting overhead by **>15×** vs. prior transformer baselines.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | **Yes** | Trained from scratch on just 10K frames (THuman2.1) yet generalizes cross-dataset to unseen subjects (AvatarReX, THuman 4.0). |
| **Real-Time** | **Yes (up to 60 FPS)** | Single-pass init + zero-network LBS animation & rendering. |
| **Multi-View** | **Yes** | Sparse multi-view RGB input. |
| **Depth-Free** | **Yes** | Pure RGB geometric back-projection; no depth supervision or depth sensors. |
| **Dynamic 3DGS Tracking** | **Yes (Canonical + LBS)** | Zero-drift persistent Gaussian identities anchored to SMPL-X vertices. |
| **Human Subject** | **Yes** | Purpose-built for full-body articulated humans (SMPL-X). |

## Performance & Speed Profile
- **>15× faster** than transformer baselines (*HumanRAM*).
- **Up to 60 FPS** interactive animation and rendering.
- Remarkably data-efficient: strong generalization from ~10K training frames.

## Strengths & Limitations
- **Strengths:** Cleanest, fastest, most data-efficient architecture for **depth-free, zero-shot, real-time multi-view human 3DGS**.
- **Limitations:** Requires known camera poses and per-frame SMPL-X poses; canonical Gaussians do not dynamically update loose cloth wrinkles from live video unless augmented with a lightweight per-frame residual head.

## Relevance to `3dgs_track`
**Core building block of Option 1 in our survey:** pair VGGT (`third_party/vggt`) for pose-free $t=0$ camera calibration + HumanGS for canonical 3DGS initialization + [Fast SAM 3D Body](./fast_sam_3d_body.md) for live RGB-only pose tracking + a lightweight residual head for live cloth dynamics.
