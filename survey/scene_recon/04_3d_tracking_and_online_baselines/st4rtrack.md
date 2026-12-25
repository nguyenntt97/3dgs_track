# St4RTrack: Simultaneous 4D Reconstruction and Tracking in the World

- **Venue / Year:** ICCV 2025 (`arXiv:2504.13152`, UC Berkeley, MPI, Stanford)
- **Topic:** Scene 04 — Feed-Forward 4D Reconstruction & Dense 3D Tracking
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A feed-forward framework that simultaneously performs dynamic 3D reconstruction and **dense 3D point tracking in a consistent world coordinate frame** directly from RGB videos via coupled temporal pointmaps.

## Core Idea & Architecture
- **Coupled Temporal Pointmaps:** Extends the DUSt3R/MonST3R pairwise pointmap paradigm so that given two frames $(I_1, I_t)$, the network predicts *two* pointmaps in the same world frame: the 3D geometry of $I_1$ at time $1$ and **where those exact points moved to at time $t$**—unifying reconstruction and dense 3D tracking in one output.
- **Long-Sequence Chaining:** Chains pairwise predictions across full video sequences using a lightweight reprojection-loss adaptation scheme to keep tracks consistent in world space.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Generalizes across unseen dynamic RGB videos. |
| **Real-Time** | Moderate | Feed-forward pairwise inference is fast, though test-time chaining/adaptation adds overhead on long videos. |
| **Multi-View** | Monocular default | Designed for monocular dynamic RGB video (pairwise formulation is extensible). |
| **Depth-Free** | Yes | Pure RGB input. |
| **Dynamic 3DGS Tracking** | Dense 3D Tracks | Outputs dense 3D point tracks in world space (needs a Gaussian attribute head for 3DGS rendering). |
| **Human Subject** | General | Template-free; handles moving humans and general scenes. |

## Strengths & Limitations
- **Strengths:** Elegantly unifies pointmap reconstruction and dense 3D tracking in a single representation (world-space paired pointmaps).
- **Limitations:** Pairwise processing is less efficient than multi-frame VGGT/D4RT architectures; no native 3DGS rendering head.

## Relevance to `3dgs_track`
Demonstrates the **coupled world-space pointmap** supervision signal—useful for designing a tracking head on top of `third_party/vggt` that predicts both current geometry and next-frame 3D point positions.
