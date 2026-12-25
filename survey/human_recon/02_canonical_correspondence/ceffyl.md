# CEFFYL: Modelling Deformable Object Shape for Improved Point Tracking

- **Venue / Year:** arXiv:2612.11240 (Dec 2026 — University of Bristol & Meta Reality Labs Research)
- **Topic:** Human 02 — Canonical-Space Deformable Shape & Long-Term Point Tracking (bridges Human 01 body priors & Scene 04 tracking)
- **Codebase:** [third_party/CEFFYL](../../../third_party/CEFFYL) | [Project Page](https://rhodriguerrier.github.io/CEFFYL/)
- **Related work and candidate ranking:** [canonical_correspondence_line.md](./canonical_correspondence_line.md)
- **Link back:** [Topic README](../../scene_recon/04_3d_tracking_and_online_baselines/README.md) | [Human 4DGS system survey](../realtime_zeroshot_multiview_human_4dgs_tracking.md)

## One-Line Summary
Maps pixels from query and target RGB frames into a **shared amodal 3D canonical shape space** (with 4 ray-intersection layers + learned 64-D local descriptors) using VGGT-style frame blocks and a `TemporalMemoryAdapter`, enabling long-term point tracking across severe non-rigid deformation and self-occlusion without running a parametric mesh fitter at inference.

## Core Idea & Architecture
From [third_party/CEFFYL/models.py](../../../third_party/CEFFYL/models.py):
- **Backbone (`SpatioTemporalNetwork`):** Takes DINOv2 patch tokens (`518×518` $\to$ `37×37 = 1369` patches) and alternates:
  1. **Single-frame `VGGT_BLOCK` layers** with 2D RoPE (`RotaryPositionEmbedding2D`).
  2. **`TemporalMemoryAdapter` modules** at intermediate layers: injects learned `frame_embed`, compresses spatio-temporal patches across $S$ frames into `num_memory_tokens` (e.g., 64) via write cross-attention $\to$ memory self-attention $\to$ read cross-attention.
- **Amodal Canonical Pointmap Head (`dpt_head`):** Predicts **4 amodal ray-intersection layers** per pixel (`[B, S, H, W, 4, ...]`), outputting 3D **canonical** coordinates (`pts3d`), confidence (`pts3d_conf`), and occupancy (`pts3d_occup`). This represents both visible front surfaces and occluded back surfaces along each camera ray in a unified rest-pose coordinate system.
- **Stage-2 Descriptor Head (`desc_head`):** With the base model frozen, trains a second `DPTHead` outputting L2-normalized `64`-D local descriptors per amodal layer (`[B, S, H, W, 4, 64]`).
- **Canonical Correspondence Tracking (`point_track_eval_CEFFYL.py`):** Instead of regressing frame-to-frame 2D optical flow or 3D deltas directly, query and target pixels are lifted into the shared canonical 3D space and matched via canonical 3D proximity, top-$k$ descriptor similarity, and occupancy filtering.

## Constraint Scorecard
| Constraint | Status | Notes |
| :--- | :---: | :--- |
| **Zero-Shot** | **Category-level** | Generalizes zero-shot to unseen instances/motions within trained deformable categories (horses, dogs, cats; trainable on humans via SMPL/SMPL-X canonicals). |
| **Real-Time** | **No (~5 FPS)** | Read off the log-scale plot in paper Fig. 7 (approximate). Tracking runs one forward pass per query/target pair, i.e. $T-1$ passes; SAM3 masks are an extra cost. |
| **Multi-View** | Monocular (ext. MV) | The paper trains and tests on query/target **pairs**. The code takes $S$ frames, but multi-view input is untested. |
| **Depth-Free** | **Yes** | Pure RGB input at inference; trained with synthetic/fitted canonical pointmaps (e.g., VAREN for *VarenPoser*). |
| **Dynamic 3DGS Tracking** | **Canonical 3D Corresp.** | Outputs **amodal canonical 3D coordinates + descriptors** for tracking, not 3DGS splats or posed 3D world-space rendering directly. |
| **Human Subject** | Animal focus (transferable) | Evaluated on *Horse10* & *Showground* (horse/dog/cat); human transfer via *MVHumanNet++* SMPL-X canonical pointmaps is plausible but **untested**, and would cover the body, not loose garments. |

## Cross-Comparison with `3dgs_track` Approaches

| Dimension | **CEFFYL** | **D4RT** (Scene 04) | **HumanGS + Fast SAM 3D Body** (Human 01) | **NoPo4D / StreamSplat** (Scene 03) |
| :--- | :--- | :--- | :--- | :--- |
| **Tracking Space** | **Amodal 3D Canonical Space** + 64-D descriptors | **World-Space 3D** via $(u, v, t_{\text{src}}, t_{\text{tgt}})$ queries | **Parametric Rig (SMPL-X / MHR)** + LBS | **Eulerian/Lagrangian 4DGS** velocity / VACC |
| **Occlusion Handling** | **Strong for self-occlusion; unreliable when other objects occlude** (stated limitation) | Good (learned spatio-temporal latent) | **Zero-drift** (persistent canonical rig) | Weak–Moderate (drifts over long occlusions) |
| **Parametric Model at Inference?** | **No** (shape prior distilled into canonical pointmap) | **No** | **Yes** (MHR / SMPL-X pose estimator required) | **No** |
| **Outputs 3DGS Directly?** | No (canonical points + descriptors) | No (3D tracks + depth/pose) | **Yes** (canonical 3DGS + 60 FPS LBS) | **Yes** (4DGS splats) |
| **Multi-Subject Support** | Single-object canonical space (needs RoI/ID separation) | Scene-level (handles multiple objects naturally) | Per-subject rig + joint rasterization | Scene-level (no explicit instance IDs) |

## Relevance to `3dgs_track` & Idea 01
1. **Parametric-Free Canonical Grounding at Inference:** *HumanGS* and *Idea 01* rely on running *Fast SAM 3D Body* every frame to map pixels to canonical space. *CEFFYL* shows an alternative: **distill canonical human shape (e.g., from `MVHumanNet++` SMPL-X meshes) directly into a VGGT-style network** that predicts amodal canonical coordinates + descriptors from RGB alone—no live mesh fitter needed!
2. **Amodal Back-Surface Awareness:** Predicting 4 amodal ray layers (`[H, W, 4, 3]`) gives immediate awareness of occluded body parts (back of torso/limbs), which can guide **visibility-gated canonical 3DGS updates** in Idea 01.
3. **Descriptor-Grounded Correction:** CEFFYL's lightweight Stage-2 `desc_head` (64-D features aligned in canonical space) could help **re-anchor drifted 3D Gaussians after self-occlusion**. It should not be relied on for *inter-subject* occlusion, which the authors list as a limitation. Descriptors add only +1.2 / +0.5 points over canonical matching alone (Horse10 / Showground).
