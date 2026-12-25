# StreamVGGT & Bounded-Memory KV Extensions (XStreamVGGT, RetrieveVGGT, RegVGGT)

- **Venue / Year:** ICLR 2026 (StreamVGGT) & arXiv 2026 (`2601.01204`, `2605.09644`, `2609.23286`)
- **Topic:** Scene 01 — VGGT-Family & Streaming Visual Geometry
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Converts VGGT from offline bidirectional batch processing into an **online causal streaming** 3D geometry transformer using historical Key-Value (KV) caching, with 2026 extensions capping KV memory for infinite-length streams.

## Core Idea & Architecture
- **StreamVGGT (ICLR 2026):** Replaces VGGT's bidirectional global attention with **frame-wise causal attention + KV caching**, allowing each incoming frame to attend to past geometric tokens without reprocessing previous frames.
- **Bounded-Memory 2026 Extensions:**
  - **XStreamVGGT (`arXiv:2601.01204`):** Tuning-free joint token pruning + dimension-adaptive quantization to compress the growing KV cache, sharply cutting VRAM and per-frame latency.
  - **RetrieveVGGT (`arXiv:2605.09644`):** Training-free query-key similarity retrieval over historical KV tokens to maintain a strict constant memory budget.
  - **RegVGGT (`arXiv:2609.23286`):** Selective token regulation that admits only a small fraction of geometrically critical tokens per frame.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Inherits VGGT's zero-shot visual geometry priors (extensions are tuning-free). |
| **Real-Time** | Yes (with KV compression) | Constant per-frame complexity $O(M)$ when paired with XStreamVGGT/RetrieveVGGT. |
| **Multi-View** | Adaptable | Causal over time; can be factorized as spatial cross-view + temporal causal attention. |
| **Depth-Free** | Yes | RGB-only streaming input. |
| **Dynamic 3DGS Tracking** | No | Outputs streaming pointmaps/poses; needs a dynamic 3DGS + tracking head. |
| **Human Subject** | Partial | Static-scene bias unless combined with dynamic masking (PAGE-4D) or motion heads. |

## Strengths & Limitations
- **Strengths:** Solves VGGT's #1 bottleneck (quadratic attention & unbounded memory) cleanly, often without retraining.
- **Limitations:** Still primarily predicts geometry/poses for static/quasi-static scenes; does not natively output tracked 3D Gaussians.

## Relevance to `3dgs_track`
Provides the **exact streaming backbone blueprint** for adapting `third_party/vggt` / `third_party/vggt_omega` into a constant-memory live multi-view encoder (Option 2 in the survey).
