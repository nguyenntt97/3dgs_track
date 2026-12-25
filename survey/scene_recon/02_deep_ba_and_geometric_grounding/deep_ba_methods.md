# Deep Bundle Adjustment (2024–2026): DeepBA, DMap, MegaSaM, VGGSfM, MASt3R-SfM & FlowMap

- **Venue / Year:** 2024–2026 (`VGGSfM` CVPR 2024, `FlowMap` 2024, `MegaSaM` 2024/2025, `MASt3R-SfM` 2025, `DMap` Sept 2026, `DeepBA` Nov 2026)
- **Topic:** Scene 02 — Deep Bundle Adjustment & Geometric Grounding
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md) | [GGPT](./ggpt.md)

## One-Line Summary
Modern learning-accelerated and differentiable Bundle Adjustment (BA) methods that replace slow CPU-bound Levenberg–Marquardt solvers with **amortized GNN updates** (*DeepBA*), **millisecond GPU Schur-complement dense BA** (*DMap*), **motion-masked dynamic BA** (*MegaSaM*), or **differentiable SfM/BA layers** (*VGGSfM*, *MASt3R-SfM*).

## Core Approaches & Theory

1. **DeepBA (*Deep Bundle Adjustment*, Nov 2026 — Chui, Andrade-Loarca & Cremers, TUM/MCML):**
   - **Theory:** **Amortized learned optimization.** Uses a weight-shared Markovian GNN (~2.04M parameters) over the view graph built from 2D matches (e.g., eLoFTR). Reads geometric residuals at each iteration and predicts camera + 3D point updates directly via message passing, trained with scale-invariant supervision.
   - **Why it matters:** Converges from a trivial **cold-start initialization** (robust to weak baselines, planar scenes, and repetitive/low-texture surfaces where classical LM gets stuck in local minima).
2. **DMap (Sept 2026 — ICLR 2027 submission):**
   - **Theory:** **GPU-parallel Dense Gauss-Newton BA on regular 2D pixel grids.** Reuses frozen multi-view foundation representations (e.g., VGGT) to decode dense correspondences, anchors tracks to source camera rays, and uses fused GPU kernels to perform **Schur complement marginalization** across millions of depth variables in parallel.
3. **MegaSaM (2024/2025 — Google DeepMind, UC Berkeley, UMich):**
   - **Theory:** **Uncertainty- & motion-masked differentiable BA.** Extends DROID-SLAM's recurrent GRU + differentiable Gauss-Newton BA layer by integrating learned pixel-wise motion probability/uncertainty masks and monocular depth priors inside the optimization loop—downweighting moving subjects so dynamic humans do not corrupt camera pose BA.
4. **VGGSfM (CVPR 2024) & MASt3R-SfM (2025):**
   - **VGGSfM:** Embeds a **differentiable Levenberg–Marquardt BA layer** (*Theseus*) behind deep 2D point trackers for end-to-end training.
   - **MASt3R-SfM:** Builds an $O(N)$ sparse scene graph via MASt3R retrieval, performs coarse global 3D pointmap alignment without RANSAC, and refines with **global 2D reprojection BA**.
5. **FlowMap (2024):**
   - **Theory:** Replaces discrete sparse BA solvers with **first-order gradient descent** matching optical-flow-induced depth/pose reprojection against point tracks.

## Accuracy & Speed Comparison (vs. GGPT BA)

| Method | Solver Theory | Accuracy Profile | Speed & Scaling | Key Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **[GGPT BA](./ggpt.md)** (CVPR 2026) | Classical sparse BA (RoMa matches) + 3D Point Transformer residuals | Fixes VGGT hallucinations & textureless gaps via ScanNet++-trained 3D residuals | Init / async speed (RoMa + classical BA too heavy for per-frame 30 FPS) | Static-scene BA assumption |
| **DeepBA** (Nov 2026) | Amortized Markovian GNN (~2.04M params) | Competitive with COLMAP/GLOMAP at moderate thresholds; **better cold-start robustness** on weak baselines/low texture (classical LM edges ahead at ultra-fine precision with pristine init) | Beats COLMAP/GLOMAP from ~10+ views; **56s** (100 iters) vs **988s** COLMAP / **793s** GLOMAP on 292 images / 3.4M matches (H100) | ~24 GB GPU VRAM on large scenes (vs <1 GB CPU); static scene |
| **DMap** (Sept 2026) | Dense Gauss-Newton on 2D grids + GPU Schur complement | SOTA sub-pixel precision (**88.6% relative-pose AUC@1° on ETH3D**); avoids sparse keypoint quantization | **Milliseconds** for Schur marginalization; **13–17× faster** than legacy dense optimization baselines; reuses frozen VGGT features | Static-scene assumption |
| **MegaSaM** (2024/25) | Motion-masked differentiable Gauss-Newton + mono depth prior | High camera & depth accuracy on **dynamic casual videos** where static BA drifts | Near-interactive; much faster than NeRF/3DGS test-time optimization | Relies on motion mask + mono depth priors |
| **VGGSfM** (CVPR 2024) | Differentiable LM (*Theseus*) | SOTA vs classical incremental SfM on CO3D, IMC, ETH3D under blur/wide baselines | Heavy compute overhead (**~4× slower training step** with Theseus enabled) | Backprop cost through 2nd-order LM |
| **MASt3R-SfM** (2025) | $O(N)$ coarse 3D alignment + global 2D BA | Robust on **textureless, wide-baseline & pure-rotation** scenes without RANSAC | Linear $O(N)$ scene graph avoids $O(N^2)$ pair matching | Offline multi-stage optimization |
| **FlowMap** (2024) | First-order GD over optical flow | High pose/depth quality for 3DGS init | Slowest (hundreds/thousands of per-scene GD steps) | First-order convergence latency |

## Compatibility with GGPT & Real-Time Stateful 3D Human Avatars
1. **`DeepBA` + `GGPT` (Drop-in Sparse BA Speedup):** Swap GGPT's classical sparse BA backend (and heavy RoMa matcher) with `eLoFTR` + `DeepBA` for cold-start, scale-invariant grounding of camera poses and sparse points.
2. **`DMap` + `GGPT` / `VGGT` (Unified Dense Grid Grounding):** Since VGGT is already in the pipeline, `DMap` reuses frozen VGGT features and solves dense BA via millisecond Schur complement marginalization—providing fast, sub-pixel BA grounding at $t=0$ or async keyframes.
3. **`MegaSaM` Motion Masking + `GGPT` (Essential for Moving Humans):** GGPT's BA assumes static geometry; adding `MegaSaM`-style motion-masked weighting lets BA ground static background/cameras cleanly while the **stateful 3D human avatar** ([HumanGS](../../human_recon/01_human_3dgs_and_body_priors/humangs.md) + [Fast SAM 3D Body](../../human_recon/01_human_3dgs_and_body_priors/fast_sam_3d_body.md)) tracks the moving subject in real time.
4. **Low Compatibility:** `FlowMap` (first-order GD too slow) and `VGGSfM` (superseded by VGGT + GGPT for feed-forward speed).
