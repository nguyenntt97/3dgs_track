# StreamSplat: Online Feed-Forward Dynamic 3D Gaussian Splatting

- **Venue / Year:** ICLR 2026 (`arXiv:2506.08862`)
- **Code:** `github.com/nickwzk/StreamSplat`
- **Topic:** Scene 03 — Feed-Forward & Streaming 4D Gaussian Splatting
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
A fully feed-forward, **causal online streaming** framework for dynamic 3D Gaussian Splatting from uncalibrated video streams of arbitrary length, using a Voxel-Aligned Causal Cache (VACC) and bidirectional deformation fields.

## Core Idea & Architecture
- **Causal Chunk/Frame Processing:** Processes incoming video frames sequentially without needing access to future frames or reprocessing the full sequence.
- **Voxel-Aligned Causal Cache (VACC):** Stores and updates historical geometric/Gaussian tokens in a 3D voxel-aligned cache, preventing unbounded memory growth and suppressing duplicate Gaussians in overlapping regions.
- **Dynamic Motion Modeling:** Uses **probabilistic sampling** and **bidirectional deformation fields** to deform existing Gaussians smoothly across incoming frames while spawning new primitives for disoccluded regions.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | Yes | Fully feed-forward; no per-scene optimization. |
| **Real-Time** | Yes (streaming) | ~1200× speedup over optimization-based 4DGS; bounded-memory online latency. |
| **Multi-View** | Adaptable | Built for uncalibrated video streams; VACC naturally extends to multi-camera rigs. |
| **Depth-Free** | Yes | Uncalibrated RGB video input. |
| **Dynamic 3DGS Tracking** | Yes (deformation) | Tracks Gaussians causally via deformation fields + persistent voxel cache. |
| **Human Subject** | General | Template-free; may lose fine finger/limb sharpness under rapid articulation. |

## Performance & Speed Profile
- ~**1200× faster** than traditional optimization-based dynamic 3DGS methods.
- Maintains tight, bounded VRAM across indefinitely long video streams via VACC.

## Strengths & Limitations
- **Strengths:** Strongest template-free blueprint for **causal, online, bounded-memory streaming 4DGS**.
- **Limitations:** Primarily evaluated on monocular/casual video streams rather than tightly synchronized 360° multi-view human rigs.

## Relevance to `3dgs_track`
Its **Voxel-Aligned Causal Cache (VACC)** is the cleanest mechanism to prevent Gaussian duplication and VRAM explosion if building a streaming template-free multi-view tracker (Option 2).
