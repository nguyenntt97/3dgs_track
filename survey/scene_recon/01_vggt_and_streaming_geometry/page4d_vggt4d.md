# PAGE-4D & VGGT4D: Dynamic/Static Disentanglement in VGGT

- **Venue / Year:** PAGE-4D (`arXiv:2510.17568`, ICLR 2026) & VGGT4D (`arXiv:2511.19971`, CVPR Findings 2026)
- **Topic:** Scene 01 — VGGT-Family & Dynamic 4D Perception
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Solves VGGT's static-scene bias by mining or predicting **dynamic motion masks** directly inside VGGT's attention layers, disentangling moving foreground subjects from static backgrounds during 4D reconstruction.

## Core Idea & Architecture
- **VGGT4D (Training-Free):** Mines implicit dynamic cues inside pretrained VGGT global attention layers using **Gram similarity and temporal aggregation** to isolate moving foreground objects without retraining.
- **PAGE-4D (*Disentangled Pose and Geometry Estimation*):** Addresses the fundamental multi-task conflict in 4D perception—camera pose estimation needs to *suppress* dynamic objects, while 3D geometry reconstruction needs to *model* them. Introduces a **dynamics-aware aggregator** that predicts motion masks natively inside the feed-forward transformer.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | VGGT4D is training-free; PAGE-4D generalizes zero-shot to dynamic scenes. |
| **Real-Time** | Partial | Inherits VGGT's batch latency unless paired with causal streaming. |
| **Multi-View** | Yes | Operates directly on VGGT's multi-view token space. |
| **Depth-Free** | Yes | RGB-only input. |
| **Dynamic 3DGS Tracking** | Partial | Separates dynamic vs. static regions, but does not output explicit 3DGS tracks alone. |
| **Human Subject** | Useful | Prevents moving humans from corrupting multi-view camera pose estimation. |

## Strengths & Limitations
- **Strengths:** Directly fixes VGGT's failure mode when a large moving human dominates the camera frame (especially with handheld or moving cameras).
- **Limitations:** Masking/disentanglement module rather than a complete real-time 4DGS tracker.

## Relevance to `3dgs_track`
Essential if your multi-angle human capture uses **moving/handheld cameras** (so the moving human does not break VGGT camera pose estimation), or for automatic **zero-shot foreground human segmentation** inside `third_party/vggt`.
