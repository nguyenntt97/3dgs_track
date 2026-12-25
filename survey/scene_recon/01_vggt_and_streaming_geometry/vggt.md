# VGGT: Visual Geometry Grounded Transformer

- **Venue / Year:** CVPR 2025 (Oxford VGG & Meta AI)
- **Topic:** Scene 01 — VGGT-Family & Visual Geometry Foundation Models
- **Local Workspace:** `third_party/vggt` (and `third_party/vggt_omega`)
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A single-pass feed-forward transformer that jointly predicts camera intrinsics/extrinsics, depth maps, dense 3D point maps, and 3D point tracks from an arbitrary number of unposed RGB images (1 to 100+) in under a second.

## Core Idea & Architecture
- **Backbone:** Extracts per-image patch tokens via a Vision Transformer (DINOv2), then applies **Alternating Attention** (frame-wise self-attention alternating with global cross-view self-attention across all input images).
- **Unified Multi-Task Heads:** Predicts all core 3D scene attributes in a single shared world coordinate frame anchored to the first image:
  - Camera head (intrinsics + extrinsics)
  - Dense DPT heads for depth maps and world-space 3D point maps (with confidence)
  - Tracking head for 2D/3D point correspondences across views
- **Why it changed the field:** Eliminates iterative SfM (COLMAP), MVS, and bundle adjustment for multi-view initialization.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Strong open-world generalization across indoor/outdoor/human scenes. |
| **Real-Time** | Partial | <1s for small/moderate batches, but offline bidirectional global attention scales $O((V \cdot T)^2)$ and cannot stream infinitely. |
| **Multi-View** | Yes | Native support for arbitrary $1 \to 100+$ unposed views. |
| **Depth-Free** | Yes | RGB-only input; predicts depth/pointmaps internally via cross-view attention. |
| **Dynamic 3DGS Tracking** | No | No native 3DGS head; biased toward static scenes for global camera alignment. |
| **Human Subject** | Partial | Good coarse multi-view human geometry, but lacks fine articulated skinning/cloth tracking. |

## Performance & Speed Profile
- Runs in **<1 second** for moderate view counts (e.g., 4–16 images) on a modern GPU.
- Memory and latency grow quadratically with total frames $V \times T$, preventing direct frame-by-frame live video streaming.

## Strengths & Limitations
- **Strengths:** Gold-standard pose-free multi-view calibration and coarse 3D initialization; already integrated in `third_party/vggt`.
- **Limitations:** Offline batch design; static-scene bias when subjects move; no native Gaussian Splatting head.

## Relevance to `3dgs_track`
Ideal as the **frame-$t=0$ pose-free multi-view calibrator and coarse 3D initializer** (replacing COLMAP), or as the pretrained backbone to adapt into a streaming causal multi-view dynamic model (see [StreamVGGT](./streamvggt.md) and [DynamicVGGT](./dynamicvggt.md)).
