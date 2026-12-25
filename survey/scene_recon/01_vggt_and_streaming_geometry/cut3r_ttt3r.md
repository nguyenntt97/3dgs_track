# CUT3R & TTT3R: Persistent-State & Test-Time-Training Streaming 3D Reconstruction

- **Venue / Year:** 2025–2026 (CVPR / ICLR / OpenReview)
- **Topic:** Scene 01 — VGGT-Family & Streaming Visual Geometry
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Replaces growing KV caches with a **fixed-size persistent recurrent state** (*CUT3R*) and **closed-form Test-Time Training updates** (*TTT3R*), achieving ~20 FPS constant-memory online 3D reconstruction over thousands of frames.

## Core Idea & Architecture
- **CUT3R (*Continuous 3D Perception Model with Persistent State*):** Maintains a compact latent 3D state tensor that is continuously read from and updated by each incoming RGB frame via cross-attention, enabling online incremental reconstruction.
- **TTT3R (*3D Reconstruction as Test-Time Training*):** Addresses catastrophic forgetting and length-generalization drift in CUT3R by framing state updates as closed-form **Test-Time Training (TTT)** with an adaptive learning rate derived from alignment confidence.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Generalizes to unseen RGB video streams without per-scene optimization. |
| **Real-Time** | Yes (~20 FPS) | Constant $O(1)$ memory and compute per frame, even over thousands of frames. |
| **Multi-View** | Adaptable | Processes sequential streams; can ingest synchronized multi-view frames per step. |
| **Depth-Free** | Yes | RGB-only input. |
| **Dynamic 3DGS Tracking** | No | Outputs pointmaps/camera poses, not explicit tracked 3D Gaussians. |
| **Human Subject** | Partial | General scene geometry; no explicit articulated human prior or cloth tracking. |

## Performance & Speed Profile
- **~20 FPS** online streaming with constant low VRAM footprint, avoiding the memory explosion of naive KV-caching.

## Strengths & Limitations
- **Strengths:** True constant-memory long-horizon stability; strong resistance to catastrophic forgetting.
- **Limitations:** Compressing a high-detail clothed human into a small recurrent state can blur fine textures/fingers unless paired with direct multi-view feature sampling.

## Relevance to `3dgs_track`
An alternative to KV-cached StreamVGGT when ultra-long continuous sessions (thousands of frames) with strict VRAM caps are required.
