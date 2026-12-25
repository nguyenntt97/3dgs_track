# 4DGT: Learning a 4D Gaussian Transformer Using Real-World Monocular Videos

- **Venue / Year:** NeurIPS 2025 Spotlight (`arXiv:2506.08015`, Meta Reality Labs & Zhejiang University)
- **Topic:** Scene 03 — Feed-Forward 4D Gaussian Splatting
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A feed-forward transformer that uses **4D Gaussians** (space-time primitives with temporal center, lifespan, and velocity) as a native inductive bias to reconstruct dynamic real-world scenes in seconds without per-scene optimization.

## Core Idea & Architecture
- **4D Gaussian Inductive Bias:** Directly predicts 4D Gaussian primitives (3D position, scale, rotation, opacity, SH color, plus temporal center, lifespan, and velocity) from real-world video frames, unifying static background and dynamic foreground in one representation.
- **Rolling-Window Processing:** Processes long video sequences (e.g., 64+ frame windows) efficiently in a feed-forward manner with adaptive density control to prune redundant primitives.
- **Real-World Video Training:** Trained entirely on real-world posed videos rather than synthetic-only 4D data, yielding strong zero-shot generalization.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Generalizes to unseen real-world dynamic videos without per-scene training. |
| **Real-Time** | Near real-time | Reconstructs 64-frame clips in seconds (window-based, not frame-by-frame causal). |
| **Multi-View** | Partial | Primarily monocular posed video (extensible to multi-view). |
| **Depth-Free** | Yes | RGB-only at inference (requires camera poses). |
| **Dynamic 3DGS Tracking** | Short-horizon | Models local velocity & lifespan within a window, not minute-long persistent IDs. |
| **Human Subject** | Partial | Template-free (handles people + general scenes), but lacks fine articulated human tracking. |

## Strengths & Limitations
- **Strengths:** Proves large-scale feed-forward 4DGS transformers can be trained directly from real-world videos with strong generalization.
- **Limitations:** Requires known camera poses; rolling-window design adds latency; lifespan-limited primitives do not maintain persistent identity over long sequences.

## Relevance to `3dgs_track`
Validates using **4D Gaussian space-time primitives + velocity** as the output parameterization for a feed-forward transformer, though we need pose-free multi-view causal adaptation for live human tracking.
