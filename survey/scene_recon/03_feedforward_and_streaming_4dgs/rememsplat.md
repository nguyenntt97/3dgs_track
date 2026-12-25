# ReMemSplat: Feed-Forward Long-Sequence Streaming 3DGS with Token Memory Retrieval

- **Venue / Year:** arXiv December 2026 (`arXiv:2612.17335`, KAIST et al.)
- **Topic:** Scene 03 — Feed-Forward & Streaming 4D Gaussian Splatting
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Scales feed-forward streaming 3D Gaussian Splatting to very long image sequences by using **token memory retrieval** to recall relevant past spatial context without accumulating error or duplicating Gaussians.

## Core Idea & Architecture
- **The Long-Stream Problem:** Naive streaming 3DGS models either run out of GPU memory (growing KV/Gaussian caches) or suffer catastrophic drift/forgetting when a subject or camera revisits previously seen angles.
- **Token Memory Retrieval:** Maintains an external geometric token memory bank and retrieves only the most spatially relevant historical tokens for each incoming frame, keeping attention cost constant while preserving global consistency.
- **Duplicate & Drift Control:** Ensures newly observed regions integrate smoothly into the existing 3DGS representation without overwriting or duplicating previously reconstructed surfaces.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Feed-forward streaming without per-scene optimization. |
| **Real-Time** | Yes (bounded) | Constant-cost retrieval keeps per-frame inference bounded on long streams. |
| **Multi-View** | Adaptable | Naturally handles revisited camera viewpoints over time. |
| **Depth-Free** | Yes | RGB-only input. |
| **Dynamic 3DGS Tracking** | Partial | Primarily focused on long-sequence streaming consistency; needs dynamic motion head for fast human articulation. |
| **Human Subject** | General | Template-free scene representation. |

## Strengths & Limitations
- **Strengths:** Directly solves long-horizon memory & drift for feed-forward streaming 3DGS.
- **Limitations:** Very new (Dec 2026); primarily addresses spatial revisiting/long-sequence stability rather than fast non-rigid human limb tracking.

## Relevance to `3dgs_track`
Useful memory-retrieval design pattern for keeping a **streaming human 3DGS model consistent across $360^\circ$ rotations** (e.g., remembering the back of a person's jacket when they turn around).
