# Dynamic 3D Gaussians (Luiten et al.), 3DGStream & HiCoM: Multi-View Online Optimization Baselines

- **Venue / Year:** 3DV 2024 (*Dynamic 3D Gaussians*), CVPR 2024 (*3DGStream*), arXiv 2024 (*HiCoM*)
- **Topic:** Scene 04 — Online Multi-View Dynamic 3DGS Reference Baselines (Non-Zero-Shot)
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
The foundational **multi-view RGB dynamic 3DGS tracking** systems—achieving accurate 6-DOF persistent Gaussian tracking and >200 FPS rendering via per-frame online optimization, serving as the quality ceiling and key contrast to zero-shot feed-forward methods.

## Core Ideas & Architectures
1. **Dynamic 3D Gaussians (Luiten et al., 3DV 2024):**
   - Fixes each Gaussian's color, opacity, and size across time while optimizing its per-frame 3D position and rotation under **local-rigidity and isometry constraints**.
   - Naturally produces **dense 6-DOF tracking** of every surface element purely via differentiable multi-view rendering (no optical flow or depth sensors).
2. **3DGStream (Sun et al., CVPR 2024):**
   - Models per-frame 3D Gaussian translations and rotations using a compact **Neural Transformation Cache (NTC)** backed by multi-resolution hash grids (Instant-NGP style), plus adaptive Gaussian addition for newly emerging geometry.
   - Renders at **~200 FPS**, with ~12 seconds per-frame training time.
3. **HiCoM (*Hierarchical Coherent Motion*, 2024):**
   - Improves sparse-view online streaming via perturbation smoothing and **Hierarchical Coherent Motion** to capture non-uniform local rigidity while slashing per-frame optimization time and preventing overfitting.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | **No** | Requires per-scene / per-frame gradient optimization (not feed-forward). |
| **Real-Time** | **Render only** | Renders at ~200 FPS, but per-frame tracking/training takes ~1–12 seconds (not live-capture real-time). |
| **Multi-View** | **Yes** | Built specifically for synchronized calibrated multi-camera rigs (e.g., Panoptic Studio, N3DV). |
| **Depth-Free** | **Yes** | Pure multi-view RGB analysis-by-synthesis. |
| **Dynamic 3DGS Tracking** | **Yes (6-DOF)** | Gold-standard persistent 6-DOF Lagrangian Gaussian tracking. |
| **Human Subject** | **Yes** | Extensively benchmarked on multi-view human performances (juggling, dancing, sports). |

## Strengths & Limitations
- **Strengths:** Sets the accuracy benchmark for persistent 6-DOF multi-view dynamic Gaussian tracking without templates or depth sensors.
- **Limitations:** Cannot run zero-shot or in real time on live camera feeds due to iterative gradient descent per frame; requires calibrated cameras.

## Relevance to `3dgs_track`
Provides the **quality upper-bound baseline** and key geometric regularization ideas (local rigidity, isometric neighborhoods, hierarchical coherent motion) that can be used as **training losses** for our zero-shot feed-forward model.
