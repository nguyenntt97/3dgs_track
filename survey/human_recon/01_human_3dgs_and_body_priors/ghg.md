# GHG: Generalizable Human Gaussians for Sparse View Synthesis

- **Venue / Year:** ECCV 2024
- **Topic:** Human 01 — Generalizable Multi-View Human 3DGS
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Reformulates zero-shot sparse-view human 3DGS as a 2D regression problem on the **UV space of a SMPL template**, using multi-scaffold surface layers to capture hair and loose clothing without depth estimation.

## Core Idea & Architecture
- **Multi-Scaffold SMPL UV Representation:** Instead of unprojecting pixels via depth maps, GHG defines multiple offset shells (scaffolds) around a parametric SMPL body mesh and unwraps them into 2D UV maps.
- **2D ConvNet Gaussian Regression:** Multi-view image features are projected onto the SMPL UV space, and a standard 2D CNN regresses 3D Gaussian attributes across the scaffold layers.
- **Zero-Shot Generalization:** Trained across multi-view human datasets (e.g., THuman2.0), enabling feed-forward reconstruction of unseen subjects from sparse calibrated views.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Generalizes to unseen clothed humans in a single forward pass. |
| **Real-Time** | Fast | 2D UV CNN + 3DGS rasterization is fast, though UV unwrapping & SMPL fitting add overhead. |
| **Multi-View** | Yes | Targets sparse calibrated multi-view cameras. |
| **Depth-Free** | Yes | Avoids stereo depth estimation by anchoring Gaussians to SMPL scaffolds. |
| **Dynamic 3DGS Tracking** | Partial | Anchoring to SMPL UV provides implicit canonical correspondence if SMPL is tracked over time. |
| **Human Subject** | **Yes** | Purpose-built for clothed humans. |

## Strengths & Limitations
- **Strengths:** Cleanly eliminates stereo depth artifacts; multi-scaffold shells handle moderate clothing thickness.
- **Limitations:** Requires calibrated cameras and accurate SMPL fitting; UV seam discontinuities; superseded in speed and simplicity by vertex-anchored transformers like [HumanGS](./humangs.md).

## Relevance to `3dgs_track`
Key stepping stone showing how **parametric scaffolds eliminate depth estimation** for sparse multi-view human 3DGS.
