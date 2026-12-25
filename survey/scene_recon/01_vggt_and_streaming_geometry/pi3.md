# $\pi^3$ (Pi3): Scalable Permutation-Equivariant Visual Geometry Learning

- **Venue / Year:** arXiv 2025
- **Topic:** Scene 01 — VGGT-Family & Visual Geometry Foundation Models
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A permutation-equivariant feed-forward visual geometry transformer that removes VGGT's reliance on a designated reference view ("frame 0"), predicting affine-invariant poses and scale-invariant point maps order-independently.

## Core Idea & Architecture
- **Problem Solved:** Models like DUSt3R and VGGT anchor the world coordinate frame to a specific reference view (frame 0). If frame 0 is occluded, blurry, or only sees the back of a subject, global alignment degrades.
- **Mechanism:** Uses a fully **permutation-equivariant** multi-view transformer architecture so that shuffling the input camera views produces identically permuted outputs with no reference-frame bias.
- **Outputs:** Affine-invariant camera poses and scale-invariant local/global 3D point maps from unposed RGB collections.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Strong generalization across open-domain image/video collections. |
| **Real-Time** | Partial | Batch feed-forward (not frame-causal streaming out of the box). |
| **Multi-View** | Yes | Excels on unordered, surround-view camera arrays. |
| **Depth-Free** | Yes | RGB-only input. |
| **Dynamic 3DGS Tracking** | No | Static geometry/pose focus; no 3DGS or temporal tracking head. |
| **Human Subject** | Partial | Better suited for 360° surround human rigs than frame-0-anchored models. |

## Strengths & Limitations
- **Strengths:** Eliminates reference-view bias—crucial when $V$ cameras surround a human from 360° and no single camera sees the whole body.
- **Limitations:** Static-scene orientation; needs temporal causal adaptation and a Gaussian/tracking head for dynamic 4DGS.

## Relevance to `3dgs_track`
A drop-in architectural improvement over standard VGGT for **360° multi-angle human rigs** where front/back/side cameras have minimal overlap with camera 0.
