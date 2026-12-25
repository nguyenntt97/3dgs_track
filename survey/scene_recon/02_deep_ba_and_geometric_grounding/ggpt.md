# GGPT: Geometry-Grounded Point Transformer (VGGT + Dense Matching + BA)

- **Venue / Year:** CVPR 2026 (ETH Zurich, TU Delft)
- **Topic:** Scene 02 — VGGT-Family, Geometric Grounding & Bundle Adjustment
- **Link back:** [Topic README](./README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Bridges feed-forward 3D foundation models (**VGGT**) and classical multi-view geometry by pairing **dense feature matching (RoMa / RoMaV2) + lightweight Bundle Adjustment (BA)** with a **3D Point Transformer** that predicts residual 3D corrections to eliminate feed-forward hallucinations.

## Core Idea & Architecture
Feed-forward transformers like VGGT predict dense point maps in a single pass, but lack explicit multi-view epipolar/reprojection constraints—leading to local misalignments, scale drift, and hallucinated surface geometry on sparse or ambiguous views. GGPT resolves this in two stages:

1. **Dense-Matching + Lightweight BA Grounding:**
   - Runs dense correspondence matching (e.g., *RoMa / RoMaV2*) across input views followed by lightweight geometric optimization (Bundle Adjustment).
   - Produces highly accurate camera poses and a **geometrically verified, partial 3D point cloud** free of neural hallucinations.
2. **Geometry-Guided 3D Point Transformer (Residual Refinement):**
   - Takes VGGT's dense (potentially hallucinated) 3D point cloud together with the BA-grounded partial 3D point cloud.
   - Uses explicit partial-geometry guidance encoding in a 3D point transformer to predict **3D residual corrections** for every dense point—preserving VGGT's completeness in textureless regions while snapping geometry to multi-view BA consistency.

*(Related lineage: **VGG-SfM** introduced differentiable 2D point tracking + BA; **VGGT-X** adds memory-efficient VGGT + adaptive global pose alignment for dense 3DGS initialization.)*

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | **Yes** | Cross-dataset generalization (trained on ScanNet++, generalizes to unseen scenes). |
| **Real-Time** | **Init / Async** | Dense matching (RoMa) + BA is too heavy for per-frame 30 FPS on video, ideal for $t=0$ or async keyframe grounding. |
| **Multi-View** | **Yes** | Explicitly designed for sparse multi-view geometric consistency. |
| **Depth-Free** | **Yes** | Pure RGB multi-view input. |
| **Dynamic 3DGS Tracking** | **3D Refinement** | Outputs corrected 3D point clouds/poses; needs a stateful 3DGS representation for live tracking. |
| **Human Subject** | General | Scene-agnostic; pairs naturally with human geometric priors (SMPL-X / MHR). |

## Extending GGPT to Real-Time Stateful 3D Human Avatars
A key limitation of running VGGT + dense matching + BA per frame is that **2D dense matching and iterative BA do not scale to 30+ FPS**, and 2D per-frame pointmaps discard temporal state. Because a **human avatar has a strong 3D geometric prior** (SMPL-X / Momentum Human Rig), we can lift the GGPT paradigm into a **real-time stateful 3D representation**:

1. **Stateful 3D Representation (Not Stateless 2D):**
   - Instead of re-predicting 2D depth/pointmaps from scratch every frame, maintain a **persistent canonical 3D Gaussian avatar** anchored to a parametric human prior ([HumanGS](../../human_recon/01_human_3dgs_and_body_priors/humangs.md) + [Fast SAM 3D Body](../../human_recon/01_human_3dgs_and_body_priors/fast_sam_3d_body.md)).
   - The persistent 3D avatar state acts as a **live temporal geometric prior**—eliminating frame-to-frame flickering and 2D occlusion hallucinations.
2. **Amortized BA Grounding ($t=0$ & Asynchronous Keyframes):**
   - Run **VGGT + dense matching + BA** once at $t=0$ (or in a low-rate asynchronous thread on keyframes) to lock camera extrinsics/intrinsics and canonical world scale without hallucinations.
3. **3D-Space Residual Correction in Real Time:**
   - Analogous to GGPT's 3D point transformer (which snaps dense VGGT points to a sparse BA-verified point cloud), use the **tracked 3D human rig + multi-view reprojection error** as the geometric anchor in 3D space, applying lightweight 3D residual corrections to loose clothing, hair, and occluded limbs at 30+ FPS.

## Strengths & Limitations
- **Strengths:** Directly fixes VGGT hallucinations and cross-view misalignments using explicit multi-view BA constraints while keeping dense completeness.
- **Limitations:** Dense matching (RoMa) + BA is not 30 FPS per-frame; static-scene formulation requires a stateful 3D rig/avatar representation for real-time dynamic humans.

## Relevance to `3dgs_track`
Provides the **exact geometric grounding pattern** to pair with our existing BA pipeline (`src/ba_sync.py`) and VGGT frontend (`src/frontend_vggt.py`): use VGGT + dense matching + BA (optionally accelerated/made dynamic-safe via [Deep BA methods](./deep_ba_methods.md) such as *DMap*, *DeepBA*, and *MegaSaM*) to eliminate initial/keyframe hallucinations, and leverage the human avatar's 3D geometric prior to maintain a **real-time stateful 3D representation** rather than stateless 2D predictions.
