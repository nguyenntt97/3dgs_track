# GPS-Gaussian & GPS-Gaussian+: Generalizable Pixel-Wise 3DGS for Real-Time Human NVS

- **Venue / Year:** CVPR 2024 Highlight (GPS-Gaussian) & IEEE TPAMI 2025 (GPS-Gaussian+)
- **Topic:** Human 01 — Generalizable Multi-View Human 3DGS
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A pioneering real-time, zero-shot multi-view human 3DGS model that regresses 2D pixel-aligned Gaussian parameter maps from sparse calibrated RGB cameras and lifts them to 3D via a jointly trained stereo depth module.

## Core Idea & Architecture
- **Pixel-Wise Gaussian Parameter Maps:** For each adjacent pair of calibrated source views, a 2D CNN/epipolar encoder regresses per-pixel Gaussian attributes (scale, rotation, opacity, color) directly in image space.
- **Stereo Depth Lifting:** A jointly trained iterative stereo matching module estimates depth maps between the two nearest source views to unproject the 2D Gaussian maps into 3D space.
- **GPS-Gaussian+ (TPAMI 2025):** Extends the framework to full human-scene rendering and broader view generalization.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Instant generalization to unseen humans and outfits without per-subject optimization. |
| **Real-Time** | **Yes** | Real-time 2K novel-view synthesis from sparse multi-view rigs. |
| **Multi-View** | Yes | Requires calibrated sparse multi-view cameras. |
| **Depth-Free** | **No** | Explicitly relies on an internal stereo depth estimation module (fails on wide baselines or textureless clothing). |
| **Dynamic 3DGS Tracking** | **No** | Purely **Eulerian** (re-splats independently per frame with zero temporal Gaussian correspondence). |
| **Human Subject** | **Yes** | Purpose-built for high-resolution clothed humans. |

## Strengths & Limitations
- **Strengths:** Fast, sharp 2K rendering; no parametric SMPL template needed (handles loose clothing/props effortlessly).
- **Limitations:** Requires calibrated cameras, relies on stereo depth matching, and provides **no temporal tracking** (flickers across frames and has no persistent Gaussian trajectories).

## Relevance to `3dgs_track`
Serves as the canonical **baseline for fast Eulerian multi-view human 3DGS**—illustrating why we need VGGT-style cross-view attention (no stereo depth) and explicit tracking (not per-frame re-splatting).
