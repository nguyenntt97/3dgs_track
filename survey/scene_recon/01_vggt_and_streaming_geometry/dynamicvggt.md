# DynamicVGGT: Learning Dynamic Point Maps for 4D Scene Reconstruction

- **Venue / Year:** CVPR 2026 (`arXiv:2603.08254`)
- **Topic:** Scene 01 — VGGT-Family & Dynamic 4D Gaussian Splatting
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Extends VGGT into **feed-forward 4D Gaussian Splatting** by predicting "Dynamic Point Maps" (current + future 3D positions) via a Motion-aware Temporal Attention branch and a velocity-supervised Dynamic 3DGS Head.

## Core Idea & Architecture
- **Dynamic Point Maps (DPM):** Predicts 3D point clouds for both current and future timestamps in a shared world coordinate system from unposed multi-camera RGB images.
- **Motion-aware Temporal Attention (MTA):** A dedicated parallel temporal branch integrated into the VGGT backbone to model motion continuity across frames without degrading static spatial geometry.
- **Dynamic 3D Gaussian Head:** Uses learnable motion tokens supervised by scene flow to directly regress temporally consistent 3D Gaussian primitives with explicit **3D velocities**.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes (in-domain) | Single-pass feed-forward; no per-scene optimization. |
| **Real-Time** | Fast feed-forward | Single forward pass; latency depends on window/view count. |
| **Multi-View** | Yes | Designed for multi-camera surround rigs (Waymo/KITTI). |
| **Depth-Free** | Yes (at inference) | RGB-only unposed input (trained with scene flow / 3D supervision). |
| **Dynamic 3DGS Tracking** | Yes (velocity) | Explicit per-Gaussian 3D velocity + future pointmap prediction. |
| **Human Subject** | No (domain gap) | Trained on autonomous driving (rigid vehicles/roads), not articulated clothed humans. |

## Strengths & Limitations
- **Strengths:** Cleanest direct blueprint for turning VGGT into a **multi-camera, unposed, feed-forward Dynamic 3DGS** predictor with explicit motion tokens.
- **Limitations:** Driving-domain weights will not transfer directly to close-range articulated humans; short-horizon velocity rather than minute-long persistent IDs.

## Relevance to `3dgs_track`
The exact **architectural template** if you want to fine-tune `third_party/vggt` on `MVHumanNet++` / `DNA-Rendering` with a Dynamic 3DGS + velocity head (Option 2).
