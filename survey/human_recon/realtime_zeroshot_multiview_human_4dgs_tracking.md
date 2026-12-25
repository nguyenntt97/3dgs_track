# Deep Research Survey: Real-Time Zero-Shot Multi-View Dynamic Gaussian Splatting & Tracking for Human Subjects (Depth-Free, VGGT-Style)

> **Target Problem:** Fast, **zero-shot** reconstruction and **explicit 3D tracking** of dynamic 3D Gaussian Splats (4DGS) of **human subjects** from **multiple camera angles**, following the feed-forward **VGGT** paradigm, operating in **real time** and **without depth sensors or explicit depth inputs**.
>
> **Survey Date:** December 2026  
> **Workspace Context:** `/home/nguyen/projects/3dgs_track` (existing components: `vggt`, `vggt_omega`, `sam-3d-body`, `RaDe-GS`, `MVHumanNet++`)

---

## 1. Executive Summary & Problem Formulation

Reconstructing and tracking a moving human as a 3D Gaussian Splat (3DGS) field from synchronized multi-view RGB cameras has historically forced a painful trade-off:
1. **Per-scene optimization methods** (e.g., *Dynamic 3D Gaussians*, *4D-GS*, *3DGStream*, *HiCoM*) deliver high visual fidelity and accurate multi-view tracking, but require seconds to hours of per-sequence optimization—violating **zero-shot** and **real-time** requirements.
2. **Feed-forward visual geometry foundation models** (e.g., *VGGT*, *AnySplat*, *$\pi^3$*) reconstruct multi-view geometry and 3DGS from unposed RGB images in a single forward pass without depth sensors, but standard bidirectional cross-frame attention scales quadratically ($O((V \cdot T)^2)$) and does not natively maintain persistent, real-time Lagrangian Gaussian tracks across long dynamic streams.
3. **Generalizable human 3DGS models** (e.g., *GPS-Gaussian*, *GHG*, *RoGSplat*, *LHM++*, *HumanGS*) achieve zero-shot human reconstruction and fast rendering, but many either depend on stereo depth estimation (*GPS-Gaussian*) or rely strictly on parametric body meshes (SMPL/SMPL-X/MHR), which struggle with loose clothing, props, and non-rigid secondary motion unless augmented with residual tracking.

### The Six Simultaneous Constraints
| Constraint | Technical Meaning | Primary Failure Mode if Violated |
| :--- | :--- | :--- |
| **Zero-Shot** | Single feed-forward pass (or causal online pass) on unseen human identities, garments, and camera layouts; no per-subject test-time optimization. | Minutes of warm-up latency before tracking starts. |
| **Real-Time** | End-to-end streaming latency $\le 33\text{–}50\text{ ms}$ (20–30+ FPS) for inference + tracking + rasterization on a single modern GPU. | Unbounded KV-cache growth or $O(N^2)$ attention OOM/slowdown. |
| **Dynamic 3DGS Tracking** | Persistent 3D trajectories (Lagrangian correspondence or explicit 3D velocity/deformation) of Gaussian primitives across time—not independent per-frame splats. | Temporal flickering, identity drift, inability to attach sensors/edits/motion analysis to body surface points. |
| **Human Subject** | Articulated skeleton, fast limb motion, hands/face detail, self-occlusion across views, and non-rigid clothing/hair deformation. | Ghosting on fast limbs, collapsed geometry under occlusion, blurred faces/hands. |
| **Multi-View (Multi-Angle)** | Fusing $V$ simultaneous camera streams (typically $V \in [3, 16]$), calibrated or unposed/uncalibrated like VGGT. | Multi-view duplication ("double-layer" Gaussians) or inconsistent world scale. |
| **Without Depth** | RGB-only at inference (no RGB-D/LiDAR). Ideally no external stereo/monocular depth network bottleneck and no hard reliance on ground-truth depth supervision. | Depth-map edge bleeding, stereo failure on textureless clothing, extra inference latency. |

### Key Takeaway from the 2025–2026 Frontier
No single off-the-shelf 2026 paper simultaneously solves all six constraints out-of-the-box at 30+ FPS for arbitrary clothed humans, **but the exact building blocks now exist**:
- **For streaming VGGT geometry:** *StreamVGGT* (ICLR 2026) + bounded-memory KV methods (*XStreamVGGT*, *RetrieveVGGT*, *RegVGGT*) and recurrent/TTT alternatives (*CUT3R*, *TTT3R* at ~20 FPS).
- **For depth-free feed-forward 4DGS + motion:** *NoPo4D* (NeurIPS 2026), *StreamSplat* (ICLR 2026), *4DGT* (NeurIPS 2025), *DynamicVGGT* (CVPR 2026), and *ReMemSplat* (Dec 2026).
- **For ultra-fast feed-forward 3D tracking:** *D4RT* (200+ FPS query-based 4D tracking), *TracksTo4DGS*, *SpatialTrackerV2* (ICCV 2025), and *St4RTrack* (ICCV 2025).
- **For zero-shot depth-free human 3DGS:** *HumanGS* (2026, up to 60 FPS via SMPL-X geometric back-projection + LBS), *LHM++* (pose-free human avatars), *RoGSplat* (sparse multi-view), and *Fast SAM 3D Body* (10× accelerated real-time Momentum Human Rig recovery).

---

## 2. Taxonomy of the 2024–2026 Research Landscape

The literature splits into **scene reconstruction** (Scene 01–04, [scene_recon](../scene_recon/README.md)) and **human reconstruction** (Human 01–02, [this folder](./README.md)). Understanding where each excels—and where it breaks under our six constraints—is essential for designing a unified architecture.

### Scene 01: VGGT-Family & Streaming Visual Geometry Foundation Models
These models establish the **multi-view, RGB-only, unposed, feed-forward** backbone paradigm.

1. **VGGT (*Visual Geometry Grounded Transformer*, CVPR 2025)**
   - **Mechanism:** Uses alternating frame-wise and global self-attention over DINOv2 patch tokens to jointly predict camera intrinsics/extrinsics, depth maps, 3D point maps, and 3D point tracks from $1\text{ to }100+$ images in a single forward pass (<1s for moderate batches).
   - **Gap for our task:** Offline/bidirectional (cannot stream continuously without recomputing), assumes mostly static scenes for global alignment, and does not directly output renderable 3DGS without an added Gaussian head.
2. **$\pi^3$ (*Pi3: Scalable Permutation-Equivariant Visual Geometry Learning*, 2025)**
   - **Mechanism:** Eliminates VGGT's dependence on a designated reference frame ("frame 0"), using a fully permutation-equivariant transformer to predict affine-invariant camera poses and scale-invariant point maps.
   - **Relevance:** Valuable for multi-angle human rigs where no single camera sees the full subject (e.g., front vs. back views).
3. **StreamVGGT (ICLR 2026) & Bounded-Memory Extensions**
   - **StreamVGGT:** Converts VGGT's global attention into **frame-wise causal attention with historical Key-Value (KV) caching**, enabling online incremental 3D reconstruction without reprocessing past frames.
   - **XStreamVGGT (arXiv:2601.01204):** Solves StreamVGGT's unbounded KV-cache growth via tuning-free joint token pruning and dimension-adaptive quantization—sharply reducing VRAM and latency for long streams.
   - **RetrieveVGGT (arXiv:2605.09644):** Maintains a constant memory budget by formulating KV maintenance as query-key similarity retrieval.
   - **RegVGGT (arXiv:2609.23286):** Admits only a small fraction of critical geometric tokens per frame for sustainable long-stream inference.
4. **CUT3R & TTT3R (Recurrent / Test-Time-Training Streaming 3D)**
   - **CUT3R:** Replaces growing KV caches with a fixed-size persistent recurrent state updated online from incoming RGB frames.
   - **TTT3R:** Formulates state updates as closed-form **Test-Time Training** weighted by alignment confidence, preventing catastrophic forgetting over thousands of frames while sustaining **~20 FPS** with constant low memory.
5. **Dynamic Extensions of VGGT**
   - **VGGT4D (arXiv:2511.19971, CVPR Findings):** Training-free attention-mining (Gram similarity + temporal aggregation across global attention layers) to separate dynamic foreground objects from static background within pretrained VGGT.
   - **PAGE-4D (arXiv:2510.17568, ICLR):** Resolves the conflict between camera pose estimation (which needs to ignore moving humans) and geometry reconstruction (which needs to capture them) via a dynamics-aware aggregator predicting motion masks inside the transformer.
   - **DynamicVGGT (arXiv:2603.08254, CVPR 2026):** Adds a *Motion-aware Temporal Attention (MTA)* branch and a velocity-supervised *Dynamic 3D Gaussian Head* predicting "Dynamic Point Maps" (current + future 3D positions) in a shared world frame. Primarily trained on autonomous driving (Waymo/KITTI), but its architectural pattern transfers directly to multi-view human capture.

---

### Scene 02: Deep Bundle Adjustment & Geometric Grounding
*Corrects feed-forward VGGT hallucinations via dense matching, learned/parallel BA, and 3D point-transformer grounding (`scene_recon/02_deep_ba_and_geometric_grounding/`).*

1. **GGPT (*Geometry-Grounded Point Transformer*, CVPR 2026)** *(+ VGGT-X lineage)*
   - **Mechanism:** Runs **dense feature matching (RoMa/RoMaV2) + lightweight BA** to obtain verified camera poses and a sparse/partial 3D point cloud, then uses a **3D Point Transformer** to predict residual 3D corrections over VGGT's dense point cloud.
   - **Relevance:** Eliminates VGGT hallucinations; when paired with a **human avatar geometric prior** (SMPL-X / MHR), BA grounding can be amortized to $t=0$ / async keyframes while the stateful 3D avatar maintains real-time 3D consistency instead of stateless 2D per-frame predictions.
2. **DeepBA (*Deep Bundle Adjustment*, Nov 2026 — TUM / MCML)**
   - **Mechanism:** Amortizes BA using a ~2.04M-param weight-shared Markovian GNN over 2D matches (e.g., eLoFTR) with scale-invariant supervision. Converges from a cold start (robust on weak baselines/low texture) and beats COLMAP/GLOMAP in wall-clock time from ~10+ views (e.g., 56s vs 988s/793s on 292 images / 3.4M matches on H100, at ~24 GB VRAM).
3. **DMap (Sept 2026)**
   - **Mechanism:** Reuses frozen VGGT representations to decode dense matches on regular 2D pixel grids, running GPU-parallel Gauss-Newton BA where **Schur complement marginalization** eliminates millions of depth variables in **milliseconds** (88.6% AUC@1° on ETH3D, 13–17× faster than legacy dense baselines).
4. **MegaSaM (2024/2025)**
   - **Mechanism:** Extends DROID-SLAM's differentiable Gauss-Newton BA with **pixel-wise motion/uncertainty masks** and monocular depth priors—downweighting moving humans so camera pose BA stays robust in dynamic scenes.
5. **VGGSfM (CVPR 2024), MASt3R-SfM (2025) & FlowMap (2024)**
   - **Mechanism:** End-to-end differentiable *Theseus* LM BA behind 2D tracks (*VGGSfM*, ~4× training step overhead), $O(N)$ sparse global alignment + 2D BA without RANSAC (*MASt3R-SfM*), and first-order GD over optical flow (*FlowMap*).

---

### Scene 03: Feed-Forward 4D Gaussian Splatting (Template-Free & Streaming)
These models directly output **dynamic 3D/4D Gaussian primitives** from RGB inputs without per-scene optimization.

1. **AnySplat (SIGGRAPH Asia 2025 / ACM TOG)**
   - **Mechanism:** Feed-forward 3DGS from unconstrained, uncalibrated multi-view images (sparse or dense). Predicts 3D Gaussians and camera parameters jointly in one pass, with voxelization/merging to suppress multi-view duplicate Gaussians.
   - **Gap:** Static scenes only; provides an ideal *frame-0 / multi-view spatial initialization* blueprint.
2. **4DGT (*4D Gaussian Transformer*, arXiv:2506.08015, NeurIPS 2025 Spotlight)**
   - **Mechanism:** Meta Reality Labs & ZJU. Uses 4D Gaussians (space-time primitives with temporal center, lifespan/scale, and velocity) as the native inductive bias of a feed-forward transformer trained on real-world videos. Uses a rolling window (e.g., 64 frames) to reconstruct dynamic scenes in seconds.
   - **Gap:** Requires posed video inputs and is window-based rather than strictly frame-by-frame causal; tracks are short-horizon (lifespan-limited) rather than persistent across minutes.
3. **NoPo4D (*No Pose, No Problem in 4D*, arXiv:2605.22190, NeurIPS 2026)**
   - **Mechanism:** First feed-forward system jointly targeting **dynamic content + multi-view videos + unposed cameras + no 3D motion/depth GT**. Introduces a **velocity decomposition** that splits 4D Gaussian motion into 2D image-plane shifts and depth-axis changes, supervised directly by pseudo-ground-truth optical flow.
   - **Relevance:** Directly addresses our *multi-view + unposed + depth-free + dynamic Gaussian* requirements.
4. **StreamSplat (arXiv:2506.08862, ICLR 2026)**
   - **Mechanism:** Causal, online feed-forward dynamic 3DGS from uncalibrated video streams of arbitrary length. Uses **probabilistic sampling**, **bidirectional deformation fields**, and a **Voxel-Aligned Causal Cache (VACC)** to keep memory bounded and achieve a ~1200× speedup over optimization-based 4DGS.
   - **Relevance:** Strongest template-free blueprint for *streaming* dynamic 3DGS.
5. **ReMemSplat (arXiv:2612.17335, Dec 2026)**
   - **Mechanism:** Feed-forward long-sequence streaming 3DGS using **token memory retrieval** to prevent drift and Gaussian duplication when revisiting viewpoints over extended streams.
6. **GGQR (*Gaussian-Grounded Query Refinement*, NeurIPS 2026)**
   - **Mechanism:** Addresses regression ambiguity and primitive redundancy in feed-forward 4DGS using plateau-shaped temporal kernels and iterative 3D-grounded cross-attention.
7. **TracksTo4DGS (2025–2026)**
   - **Mechanism:** Decouples motion from appearance. Freezes strong foundation point trackers (e.g., *AllTracker* / *CoTracker3*) to define explicit 3D Gaussian trajectories, compresses them through a **sparse trajectory bottleneck**, and decodes Gaussian appearance attributes (color, opacity, scale, rotation) via a lightweight Attribute Network.
   - **Relevance:** Proves that **explicitly decoupling tracking from Gaussian appearance** yields far stronger zero-shot generalization than learning motion purely from photometric rendering losses.

---

### Scene 04: Feed-Forward 3D Point Tracking & Online Optimization Baselines
1. **D4RT (*Dynamic 4D Reconstruction and Tracking*, Google DeepMind, CVPR 2026)**
   - **Mechanism:** Encodes a video into a compact global spatio-temporal representation and uses an **independent coordinate query decoder**—given any query $(x, y, t_{\text{src}}, t_{\text{tgt}})$, it directly outputs the 3D position in world space.
   - **Speed:** **200+ FPS** on an NVIDIA A100 (~9× faster than VGGT) for tracking and pose estimation because it avoids dense per-frame decoding.
2. **St4RTrack (arXiv:2504.13152, ICCV 2025)**
   - **Mechanism:** Feed-forward simultaneous 4D reconstruction and dense 3D point tracking in a consistent world coordinate frame from RGB videos via coupled temporal pointmaps.
3. **SpatialTrackerV2 (ICCV 2025)**
   - **Mechanism:** Feed-forward monocular 3D point tracker decomposing world-space motion into scene geometry, camera ego-motion, and pixel-wise 3D object motion.
4. **TAPIP3D (NeurIPS 2025)**
   - **Mechanism:** Lifts 2D features into a camera-stabilized persistent 3D feature cloud and uses **3D Neighborhood-to-Neighborhood (N2N) attention** for long-term tracking under heavy occlusion.
5. **AllTracker (ICCV 2025)**
   - **Mechanism:** Ultra-compact (~16M params) dense all-pixel long-range tracker at high resolution ($768 \times 1024$) blending spatial 2D convolutions with pixel-aligned temporal attention.
6. **Online Optimization Baselines (Non-Zero-Shot Reference Points)**
   - **Dynamic 3D Gaussians (Luiten et al., 3DV 2024):** Multi-view calibrated RGB, persistent 6-DOF Gaussian tracking via local rigidity losses. High tracking accuracy, but slow per-frame optimization.
   - **3DGStream (CVPR 2024) & HiCoM (2024):** Online multi-view streaming via Neural Transformation Cache (NTC) / Hierarchical Coherent Motion. Renders at ~200 FPS, but still requires ~1–12 seconds of per-frame optimization (not zero-shot or live-capture real-time).

---

### Human 01: Feed-Forward / Generalizable Multi-View Human 3DGS
These models exploit **human structural priors** to achieve much higher geometric fidelity and cleaner tracking on articulated bodies.

1. **GPS-Gaussian & GPS-Gaussian+ (CVPR 2024 Highlight / IEEE TPAMI 2025)**
   - **Mechanism:** Regresses 2D pixel-aligned Gaussian parameter maps from sparse calibrated multi-view RGB images, lifted into 3D via a jointly trained stereo depth module. Real-time 2K rendering.
   - **Gap:** Relies explicitly on stereo depth estimation between adjacent views (struggles on wide baselines and textureless clothing) and produces **per-frame Eulerian splats** (no temporal Gaussian tracking).
2. **GHG (*Generalizable Human Gaussians*, ECCV 2024)**
   - **Mechanism:** Maps 3D Gaussian regression onto the **2D UV space of a SMPL template** using multi-scaffold layers (capturing hair/clothing offset from the body surface) from sparse calibrated views.
   - **Gap:** Requires SMPL fitting and calibrated views; primarily static-frame synthesis unless paired with a real-time pose tracker.
3. **RoGSplat (CVPR 2025)**
   - **Mechanism:** Designed for very sparse multi-view setups (e.g., 4 cameras with minimal overlap). Lifts SMPL vertices into 3D prior points fused with both pixel-level and voxel-level features for robust zero-shot human 3DGS.
4. **LHM & LHM++ (*Large Animatable Human Reconstruction Model*, 2025–2026)**
   - **Mechanism:** Multimodal Body-Head Transformer (*LHM*) and pose-free Encoder-Decoder Point-Image Transformer (*LHM++*) that turn single or sparse **pose-free** RGB images into animatable 3D Gaussian avatars in seconds without camera calibration.
   - **Relevance:** Demonstrates that pose-free, depth-free, zero-shot animatable human 3DGS is viable at scale.
5. **HumanGS (arXiv, April 2026)**
   - **Mechanism:** Sparse multi-view RGB + SMPL-X poses → **no depth supervision, no UV unwrapping, no repeated network inference per frame**. Uses geometric back-projection to attach multi-scale image features to SMPL-X vertices, then a lightweight transformer + MLP decodes canonical 3D Gaussians per vertex (1 surface-regularized Gaussian + $K$ unconstrained Gaussians for loose clothing/hair).
   - **Speed:** >15× faster than prior transformer baselines (*HumanRAM*); animates at **up to 60 FPS** via Linear Blend Skinning (LBS) + 3DGS rasterization with **zero network calls after initialization** (once driven by live SMPL-X poses).
6. **SAM 3D Body & Fast SAM 3D Body (Meta, 2025–2026)** *(already in `third_party/sam-3d-body`!)*
   - **Mechanism:** Promptable monocular full-body 3D human mesh recovery using the **Momentum Human Rig (MHR)**—which decouples skeletal kinematics from surface shape and handles severe occlusions robustly.
   - **Speed:** *Fast SAM 3D Body* (2026) applies training-free acceleration for a **>10× speedup**, enabling real-time RGB-only body pose/mesh tracking.
   - **Relevance:** Can serve as the **real-time depth-free kinematic driver** for a multi-view human 3DGS tracker!

---

### Human 02: Canonical Correspondence
These models map pixels to a shared canonical surface, so a body point keeps its identity through deformation and self-occlusion.

1. **CEFFYL (*Modelling Deformable Object Shape for Improved Point Tracking*, arXiv:2612.11240, Dec 2026)** *(already in `third_party/CEFFYL`!)*
   - **Mechanism:** Uses VGGT-style frame blocks + a `TemporalMemoryAdapter` to lift RGB pixels into a **shared amodal 4-layer canonical 3D shape space** + 64-D local descriptors (`dpt_head` + `desc_head`). Tracks points across severe non-rigid deformation and self-occlusion via canonical 3D proximity + descriptor matching, without running a parametric mesh fitter at inference.
   - **Gap:** ~5 FPS, animal-trained, and unreliable when *other* objects occlude the subject.
   - **Line of work:** Human alternatives (*NLF*, *Dense4D*, *Proteus*), multi-view tracking (*MV-TAP*) and the *Tele360* baseline are ranked in [canonical_correspondence_line.md](./02_canonical_correspondence/canonical_correspondence_line.md).

---

## 3. Comprehensive Comparison Matrix

### Scene Reconstruction Methods

| Method | Year / Venue | Multi-View | Pose-Free (VGGT-like) | Depth-Free (Inference) | Human Prior | Gaussian Tracking Type | Zero-Shot | Inference / Tracking Speed | Key Limitation for Our Goal |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- |
| **VGGT** | 2025 CVPR | Yes | Yes | Yes | None | Sparse/dense tracks (static bias) | Yes | <1s / batch (offline) | Offline batch, static bias, no native 3DGS head |
| **GGPT** | 2026 CVPR | Yes | Yes (BA-refined) | Yes | None | Residual 3D point refinement | Yes | Init / async BA | Dense matching + BA too heavy for per-frame 30 FPS |
| **DeepBA / DMap** | 2026 | Yes | Yes (GNN / Dense BA) | Yes | None | None (pose + 3D points/depth) | Yes | **ms** (*DMap*) / 56s 292-view (*DeepBA*) | Static-scene BA assumption; no 3DGS head |
| **MegaSaM** | 2024/25 | Mono | Yes (diff. BA) | Yes | None (motion mask) | None (camera + dense depth) | Yes | Near-interactive SLAM | Monocular SLAM focus; no 3DGS head |
| **StreamVGGT / XStreamVGGT** | 2026 ICLR / arXiv | Yes | Yes | Yes | None | Implicit causal geometry | Yes | Interactive / streaming | Static-scene bias; no explicit 4DGS tracking head |
| **TTT3R** | 2025/26 | Yes | Yes | Yes | None | Implicit recurrent state | Yes | **~20 FPS** | Pointmap only; no 3DGS rendering or Lagrangian tracks |
| **DynamicVGGT** | 2026 CVPR | Yes | Yes | Yes | None | Explicit 3D velocity (DPM) | Yes | Fast feed-forward | Trained on driving (rigid/vehicles), not articulated humans |
| **NoPo4D** | 2026 NeurIPS | **Yes** | **Yes** | **Yes** | None | Decomposed 2D+depth velocity | **Yes** | Single forward pass | Short-horizon velocity; not long-term persistent ID |
| **4DGT** | 2025 NeurIPS | Mono / Multi | No (posed) | Yes | None | 4D Gaussian lifespan + vel. | Yes | Seconds / 64-frame win | Needs camera poses; rolling window (not frame-causal) |
| **StreamSplat** | 2026 ICLR | Mono / Stream | Yes | Yes | None | Bidirectional deform + VACC | Yes | ~1200× vs opt (stream) | Primarily monocular video streams; non-rigid human limits |
| **TracksTo4DGS** | 2025/26 | Mono / Multi | Partial | Yes | None | **Explicit dense 3D tracks** | Yes | Fast feed-forward | Bounded by upstream tracker latency; non-causal default |
| **D4RT** | 2026 CVPR | Mono (ext. MV) | Yes | Yes | None | **Query-based 3D tracks** | Yes | **200+ FPS** (A100) | Outputs 3D points/tracks, not 3DGS splats natively |
| **MV-TAP** | 2026 CVPR | **Yes** | No | **Yes** | None | 2D tracks in every view | Yes | Not found | Needs queries in all views; 2D output |
| **3DGStream / HiCoM** | 2024 CVPR | Yes | No | Yes | None | Per-frame 6-DOF transform | **No** | ~1–12s/frame opt | Requires per-frame optimization (not zero-shot) |

### Human Reconstruction Methods

| Method | Year / Venue | Multi-View | Pose-Free (VGGT-like) | Depth-Free (Inference) | Human Prior | Gaussian Tracking Type | Zero-Shot | Inference / Tracking Speed | Key Limitation for Our Goal |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :---: | :--- | :--- |
| **GPS-Gaussian+** | 2025 TPAMI | Yes | No | **No** (stereo) | None (mask) | None (Eulerian per-frame) | Yes | Real-time (2K) | Needs stereo depth & calibrated rigs; no temporal tracks |
| **RoGSplat** | 2025 CVPR | Yes (sparse) | No | Yes | SMPL | None (per-frame) | Yes | Fast feed-forward | Needs calibrated poses + SMPL per frame |
| **LHM++** | 2025/26 | Single / Sparse | **Yes** | **Yes** | SMPL-X | Canonical + LBS | Yes | Seconds init, RT anim | Static canonical avatar; no live non-rigid cloth tracking |
| **HumanGS** | 2026 arXiv | **Yes** (sparse) | No | **Yes** | SMPL-X | **Canonical + LBS** | **Yes** | **Up to 60 FPS** anim | Needs SMPL-X poses; no live cloth/hair dynamics update |
| **Tele360** | 2026 arXiv | **Yes** (4–6) | **Yes** | **Yes** | None (mask) | None (Eulerian per-frame) | Yes | **35.4 ms** (6 views, RTX 5090) | No Gaussian identity; possible flicker |
| **CEFFYL** | 2026 arXiv | Mono (ext. MV) | N/A (canonical) | **Yes** | Distilled canonical (no test rig) | **Amodal canonical 3D + 64-D desc** | Category-level | ~5 FPS (paper Fig. 7) | Canonical pointmap only (no 3DGS / world pose); animal-trained |
| **NLF** | 2024 NeurIPS | Mono (batch views) | N/A (per-crop) | **Yes** | Learned canonical body volume | **Any canonical body point → 3D** | Yes | **79 FPS** / 410 batched (RTX 3090) | Body only; no temporal or cross-view fusion |
| **Dense4D** | 2026 arXiv | Mono | N/A (person crops) | **Yes** | None (human-trained) | **Reference-time surface, incl. clothing/hair** | Yes | 100 frames in 4.7 s (GH200) | Not causal; code unreleased; 974M params |

---

## 4. Deep Technical Analysis of the Key Bottlenecks

### 4.1 Eliminating Depth Sensors & Depth Bottlenecks ("Without Depth")
Why do older real-time human 3DGS pipelines (e.g., *GPS-Gaussian*) rely on depth? Because lifting 2D pixel-aligned Gaussian maps into 3D requires knowing each pixel's ray distance $d$. Modern 2025–2026 methods eliminate depth sensors and brittle external stereo matchers in three distinct ways:
1. **Implicit Multi-View Triangulation via Cross-View Attention (VGGT, AnySplat, NoPo4D):** Alternating intra-view and cross-view self-attention implicitly learns epipolar matching and predicts 3D pointmaps $\mathbf{P}_v \in \mathbb{R}^{H \times W \times 3}$ directly in a shared world frame—handling wide camera baselines ($45^\circ\text{–}90^\circ$) where stereo matching fails.
2. **Optical-Flow-Supervised Velocity Decomposition (NoPo4D):** Instead of requiring 3D scene flow or depth-sensor supervision for dynamic motion, 3D Gaussian velocity $\mathbf{v}_i$ is decomposed into an image-plane component $\Delta \mathbf{u}_i$ and a ray-depth component $\Delta z_i$, supervised by 2D optical flow and multi-view photometric reprojection.
3. **Parametric Geometric Back-Projection (HumanGS, RoGSplat):** Instead of unprojecting pixels via depth, 3D vertices of a human body prior (SMPL-X or MHR) are *projected* into each RGB camera view to sample multi-scale 2D image features. Depth ambiguity is solved by the body manifold, with small learned 3D offsets $\Delta \mathbf{x}_i$ modeling hair and loose garments.

### 4.2 Breaking the Quadratic Attention Bottleneck for Real-Time Streaming
A naive VGGT-style transformer processing $V=6$ views over $T=30$ frames at $518 \times 518$ resolution ($1369$ patch tokens/image) faces $N = V \cdot T \cdot 1369 \approx 246{,}420$ tokens—completely infeasible for real-time 30 FPS streaming. Four proven techniques solve this:
1. **Causal KV-Caching + Memory Compression (*StreamVGGT* → *XStreamVGGT* / *RetrieveVGGT* / *RegVGGT*):** Compute attention only for the current multi-view time slice $t$ against a compressed/retrieved memory bank of past KV tokens, keeping per-step complexity constant $O(V \cdot M)$ where $M$ is the fixed memory budget.
2. **Spatial Voxel-Aligned Caching (*StreamSplat* VACC / *ReMemSplat*):** Pool or merge overlapping tokens/Gaussians in 3D voxel space so static background and already-observed body surfaces do not accumulate duplicate primitives across time.
3. **Recurrent / Test-Time-Training State (*CUT3R* / *TTT3R*):** Compress history into a fixed-size latent state updated in $O(1)$ per frame (~20 FPS).
4. **Decoupled Sparse Query Decoding (*D4RT* / *TracksTo4DGS*):** Run a lightweight encoder on incoming frames, then query only the active Gaussian centers (or a sparse set of $K \approx 2{,}000\text{–}8{,}000$ control nodes / skinning handles) rather than decoding dense pixel-aligned heads at every frame—unlocking **>100–200 FPS** tracking.

### 4.3 True Dynamic Gaussian Tracking: Four Representation Paradigms
What does it mean to *track* a dynamic Gaussian splat? There are four distinct levels of temporal coherence:

| Level | Paradigm | Representative Works | Pros | Cons for Human Tracking |
| :--- | :--- | :--- | :--- | :--- |
| **L0** | **Eulerian (Per-Frame Re-Splatting)** | GPS-Gaussian, RoGSplat | Simple, handles topology changes | No temporal identity; severe view-temporal flickering |
| **L1** | **Short-Horizon 4D Velocity** | 4DGT, NoPo4D, DynamicVGGT | Template-free, handles arbitrary objects | Gaussians die/respawn; no minute-long persistent tracks |
| **L2** | **Lagrangian Dense 3D Tracking** | D4RT, St4RTrack, TracksTo4DGS, Luiten et al. | True persistent 3D trajectories for arbitrary geometry | Drift under long self-occlusions; high compute if dense |
| **L3** | **Canonical Rig + Non-Rigid Residual** | HumanGS, LHM++, SAM 3D Body (MHR) + Offset Head | **Zero drift** across arbitrary duration; instant occlusion recovery; 60+ FPS LBS | Needs a residual branch for loose clothing, hair, and hand-held props |

**Critical Insight:** For human subjects specifically, **L3 (Canonical Rig + Non-Rigid Residual)** combined with **L2 (Sparse 3D Query Tracking for loose clothing/residuals)** gives the best of all worlds: zero skeletal drift under 360° self-occlusion, real-time speed, and high-fidelity non-rigid cloth motion.

### 4.4 Amortizing BA Grounding & Calibration in Stateful 3D Human Avatars
In many multi-angle human capture setups, cameras are stationary (or move slowly).
- **Correcting VGGT hallucinations via BA (*GGPT* + *Deep BA* pattern):** Pure feed-forward VGGT predictions lack explicit epipolar/reprojection constraints and can hallucinate geometry or misalign views. Running **VGGT + dense matching + lightweight BA** (as in *GGPT* and `src/ba_sync.py`)—or accelerating that grounding with *DMap* (ms GPU Schur-complement dense BA on frozen VGGT features) or *DeepBA* (cold-start GNN BA)—**once at $t=0$** (or asynchronously on keyframes) locks camera extrinsics/intrinsics and canonical scale with zero hallucination.
- **Stateful 3D Representation vs. Stateless 2D:** Running dense 2D matching + BA every frame is too slow for 30+ FPS. Because a human avatar has a strong **3D geometric prior** (SMPL-X / MHR), we replace stateless 2D per-frame depth/pointmaps with a **persistent stateful 3D canonical 3DGS avatar** driven live by kinematics (`Fast SAM 3D Body` + `HumanGS`), using 3D-space residual updates (analogous to GGPT's 3D point transformer) to correct local cloth/limb errors in real time.
- **Moving multi-camera rig / Dynamic humans:** Use *MegaSaM*-style motion-masked differentiable BA (or *PAGE-4D* / *VGGT4D* dynamic masking) so moving humans do not corrupt camera pose BA while the stateful 3D avatar tracks the body.

---

## 5. Recommended System Architectures for `3dgs_track`

Based on the existing repositories in `/home/nguyen/projects/3dgs_track/third_party` (`vggt`, `vggt_omega`, `sam-3d-body`, `RaDe-GS`) and dataset (`MVHumanNet++`), below are **three concrete architectural blueprints** ranked by feasibility and latency.

### Architecture Option 1 (Recommended for Fastest Path to 30–60 FPS): Hybrid VGGT + Fast MHR/SMPL-X + Residual Dynamic 3DGS
*Combines VGGT/AnySplat (pose-free multi-view init), Fast SAM 3D Body (real-time depth-free kinematic tracking), HumanGS (single-pass canonical Gaussian initialization), and a lightweight multi-view residual updater.*

```mermaid
flowchart LR
    subgraph Init["Frame t=0 (One-Time, ~0.4-0.8s)"]
        RGB0["Multi-View RGB (t=0)"] --> VGGT["VGGT / vggt_omega<br/>(Pose-Free Camera + Coarse 3D)"]
        RGB0 --> Body0["SAM 3D Body / MHR<br/>(Canonical Mesh + Rig)"]
        VGGT --> Align["Multi-View Rig Alignment"]
        Body0 --> Align
        Align --> CanGS["HumanGS-Style Canonical Decoder<br/>(Surface + Cloth/Hair Gaussians)"]
    end

    subgraph Live["Live Streaming Loop (Frame t > 0, Target: <33 ms / 30+ FPS)"]
        RGBt["Multi-View RGB (t)"] --> Enc["Lightweight Shared ViT/CNN<br/>(Multi-View Features)"]
        Enc --> PoseT["Multi-View Fast SAM 3D Body<br/>(Live MHR/SMPL-X Pose)"]
        PoseT --> LBS["LBS Kinematic Warping<br/>(Zero-Drift Base Tracking)"]
        CanGS --> LBS
        LBS --> Res["Sparse Residual Motion Head<br/>(Cross-View Feature Sampling -> dx, dq)"]
        Enc --> Res
        Res --> Rast["3DGS / RaDe-GS Rasterizer<br/>(>150 FPS)"]
    end
```

- **Why this works best right now:**
  - **Depth-Free:** Uses VGGT at $t=0$ for pose-free multi-view calibration and geometric back-projection (no depth sensor, no stereo matcher).
  - **Zero-Shot:** Both VGGT, SAM 3D Body, and a HumanGS-style canonical decoder trained on `MVHumanNet++` / `THuman2.1` / `DNA-Rendering` generalize zero-shot to unseen humans.
  - **True Persistent Tracking:** Every Gaussian is permanently indexed by its parent rig vertex/triangle + local offset, giving exact 6-DOF tracking even when a limb disappears behind the torso and reappears 50 frames later.
  - **Realistic 30 FPS Latency Budget (RTX 4090 / A100, $V=4\text{–}6$ views at $512 \times 512$):**
    - Shared multi-view image encoder (TensorRT/FP16): **~6–8 ms**
    - Multi-view Fast SAM 3D Body / MHR pose update: **~10–12 ms**
    - LBS warping + sparse residual offset MLP (querying projected multi-view features): **~4–6 ms**
    - 3DGS / RaDe-GS rasterization: **~2–4 ms**
    - **Total:** **~22–30 ms (33–45 FPS)**

---

### Architecture Option 2 (Purely Template-Free, VGGT-Native): Streaming Multi-View VGGT + Explicit Velocity & Query Tracking
*If you explicitly want **zero human template (no SMPL/MHR)** so the exact same model tracks loose dresses, capes, carried objects, or multi-person interactions.*

```mermaid
flowchart LR
    RGBt["Multi-View RGB (t)"] --> Patch["DINOv2 / ViT Patch Encoder"]
    Patch --> Spatial["Cross-View Spatial Attention<br/>(Multi-View Triangulation)"]
    Spatial --> Causal["Causal Temporal Attention<br/>+ XStreamVGGT / VACC Memory"]
    Causal --> GSHead["Feed-Forward 3DGS Head<br/>(Mean, Scale, Rot, Opacity, SH)"]
    Causal --> TrackHead["D4RT-Style Query Tracker /<br/>NoPo4D Velocity Head"]
    TrackHead --> Propagate["Lagrangian Gaussian Propagation<br/>+ Confidence Fusion"]
    GSHead --> Propagate
    Propagate --> Rast["3DGS Rasterizer"]
```

- **Core Components:**
  1. **Backbone:** Adapt `vggt` / `vggt_omega` into a **factorized Space-Time Causal Transformer** (spatial cross-view attention within frame $t$, causal temporal attention to a bounded KV cache via *XStreamVGGT* pruning or *StreamSplat* VACC).
  2. **Tracking Head:** Instead of only outputting per-frame pointmaps, attach a **D4RT-style lightweight query decoder** that takes the previous frame's active Gaussian 3D positions (or a sparse set of $K=4096$ anchor nodes + Dual-Quaternion skinning) and predicts their new 3D positions/rotations at time $t$, supervised by optical flow (like *NoPo4D*) + 3D point tracks (like *PointOdyssey* / *MVHumanNet++* synthetic tracks).
  3. **Confidence-Gated Fusion:** Update tracked Gaussians with new appearance/position residuals; spawn new Gaussians only in disoccluded regions where rendered alpha/confidence is low.
- **Trade-offs:**
  - **Pros:** 100% template-free, handles arbitrary props/clothing/multi-person scenes, purely VGGT-native.
  - **Cons:** Harder to train from scratch; requires large-scale 4D multi-view video data (`MVHumanNet++`, `DNA-Rendering`, `ActorsHQ`, `Stereo4D`); more susceptible to identity drift over long (>500 frame) self-occlusions than Option 1.
  - **Expected Speed:** **15–25 FPS** (with FP16 + KV pruning + sparse anchor queries).

---

### Architecture Option 3 (Track-First Decoupled Pipeline): D4RT / St4RTrack + Sparse-Bottleneck 3DGS Decoder
*Follows the **TracksTo4DGS** philosophy: decouple geometry/tracking completely from Gaussian appearance.*
- **Pipeline:**
  1. Run a multi-view adapted **D4RT** (200+ FPS query-based 4D tracker) to track $K$ canonical 3D anchor points across all views and frames.
  2. Use a frozen multi-view Gaussian initializer (*AnySplat* / *VGGT-GS*) at $t=0$ to generate the initial 3DGS attached to the $K$ anchors via k-NN skinning (similar to *Dynamic 3D Gaussians* / *SC-GS* control points).
  3. Drive the Gaussians in real time using the live anchor trajectories from D4RT, with a small CNN/MLP refining view-dependent shading/opacities.
- **Trade-offs:** Very fast tracking and clean modularity, but currently requires extending monocular D4RT to synchronized multi-view input.

---

### Decision Matrix: Which Architecture to Build?
| Criterion | Option 1: Hybrid VGGT + MHR + Residual GS | Option 2: Streaming Dynamic-VGGT (Template-Free) | Option 3: D4RT Anchors + 3DGS Decoder |
| :--- | :---: | :---: | :---: |
| **Engineering Risk (2026)** | **Low–Medium** (reuses `vggt` + `sam-3d-body`) | High (custom training & KV engineering) | Medium–High (needs multi-view D4RT) |
| **Real-Time 30+ FPS Feasibility** | **Highest (33–45 FPS)** | Medium (15–25 FPS) | High (30–60 FPS once MV-D4RT exists) |
| **Long-Term Tracking Stability** | **Excellent (zero drift via rig)** | Moderate (drifts on long occlusion) | Good |
| **Loose Clothing & Props** | Good (with residual offsets) | **Excellent (fully general)** | Good–Excellent |
| **Training Data Requirement** | Moderate (`MVHumanNet++` + `THuman2.1`) | Large (multi-view 4D + flow + tracks) | Moderate (appearance decoder only) |

---

## 6. Datasets & Evaluation Benchmarks

Since [datasets/MVHumanNet++.txt](./datasets/MVHumanNet++.txt) is already in your workspace, here is how `MVHumanNet++` fits into the broader multi-view dynamic human ecosystem:

| Dataset | Subjects / Sequences | Views | Key Strengths | Best Used For |
| :--- | :--- | :--- | :--- | :--- |
| **MVHumanNet / MVHumanNet++** | 4,500+ identities, 9,000+ outfits | 48 synchronized cameras | Largest-scale multi-view clothed human diversity + SMPL-X + masks | **Primary pre-training** for zero-shot multi-view human 3DGS & VGGT fine-tuning |
| **DNA-Rendering** | 500+ subjects, 1,187 motions | 60 synchronized cameras (up to 4K) | Extreme clothing, props, fast complex actions, high visual fidelity | Training non-rigid clothing residuals & evaluating zero-shot generalization |
| **ActorsHQ** | 8 actors, high-res 4D sequences | 160 cameras (12MP) | Ultra-sharp geometry & cloth wrinkles | Fine-grained novel-view synthesis & dynamic surface tracking evaluation |
| **4D-Dress** | 64 outfits, 520 motion sequences | Multi-view + 4D scans | Ground-truth 4D cloth + body vertex correspondences | **Evaluating 3D Gaussian tracking accuracy on loose garments** |
| **THuman2.1 / THuman4.0** | 2,500+ scans (2.1); dynamic multi-view (4.0) | Dense / 24 cameras | Clean canonical geometry; HumanGS proved 10K frames suffices for strong generalization | Fast prototyping & ablation benchmarks |
| **ZJU-MoCap / Panoptic Studio** | Classic benchmarks | 21–31 cameras | Standard comparability against legacy 3DGS baselines (3DGStream, Dynamic 3DGS) | Paper comparison tables |

### Recommended Evaluation Metrics
1. **Novel-View Rendering Quality:** PSNR, SSIM, LPIPS on held-out camera angles (unseen subjects = zero-shot split).
2. **3D Tracking Accuracy (Crucial—do not evaluate rendering alone!):**
   - **$\text{AJ}_{3D}$ (Average Jaccard 3D)** & **$\delta_{\text{avg}}^{3D}$** (percentage of tracked Gaussians within threshold distances of GT 3D surface vertices, e.g., 1cm / 2cm / 5cm on *4D-Dress* or *MVHumanNet++* mesh trajectories).
   - **MTE (Median Trajectory Error)** in cm across 100–500 frames.
   - **Occlusion Accuracy (OA):** Correct visibility/re-identification after self-occlusion.
3. **System Efficiency:** End-to-end latency (ms/frame), peak VRAM (GB) at $T=100$ and $T=1000$ frames (testing for KV-cache leak), and initialization time ($t=0$).

---

## 7. Open Challenges & 2026 Research Gaps

1. **Multi-View Duplicate Gaussians ("Double-Shell" Artifacts):** Pixel-aligned feed-forward models predict one Gaussian per pixel per camera, causing $V\times$ over-density and z-fighting. Solutions like *AnySplat*'s voxel merging or *HumanGS*'s canonical vertex anchoring are essential.
2. **Fast Limb Motion Blur & Rolling Shutter:** Real-time multi-camera rigs at 30 FPS exhibit motion blur on swinging hands/feet, which degrades VGGT cross-view attention. Incorporating temporal velocity priors (*NoPo4D* / *DynamicVGGT*) or rig-based kinematic interpolation (*HumanGS*) mitigates blur.
3. **Identity Drift vs. Topological Changes:** Purely Lagrangian trackers drift after 300+ frames of occlusion; purely Eulerian predictors flicker. Hybrid **Confidence-Gated Canonical + Residual** designs remain an open sweet spot for publication.
4. **Relighting & View-Dependent Appearance:** Feed-forward SH (Spherical Harmonics) prediction from sparse views often bakes shadows into albedo; as a human turns $180^\circ$, canonical Gaussians need lightweight live lighting/SH residual updates from the current multi-view RGB frames.

---

## 8. Key References

### Scene 01: VGGT & Streaming Visual Geometry
- **VGGT:** Wang et al., *VGGT: Visual Geometry Grounded Transformer*, CVPR 2025.
- **$\pi^3$ (Pi3):** *Pi3: Scalable Permutation-Equivariant Visual Geometry Learning*, arXiv 2025.
- **StreamVGGT:** *StreamVGGT: Streaming Visual Geometry Transformer*, ICLR 2026.
- **XStreamVGGT:** *XStreamVGGT: Tuning-Free KV Cache Compression for Streaming 3D Reconstruction*, arXiv:2601.01204 (2026).
- **RetrieveVGGT:** *RetrieveVGGT: Constant-Memory Streaming 3D Reconstruction via Retrieval*, arXiv:2605.09644 (2026).
- **RegVGGT:** *RegVGGT: Token Regulation for Sustainable Visual Geometry Grounding*, arXiv:2609.23286 (2026).
- **CUT3R / TTT3R:** *Continuous 3D Perception Model with Persistent State* (2025) & *TTT3R: 3D Reconstruction as Test-Time Training* (2025/2026).
- **PAGE-4D:** *Disentangled Pose and Geometry Estimation for VGGT-4D Perception*, arXiv:2510.17568, ICLR 2026.
- **VGGT4D:** *Mining Dynamic Cues in Visual Geometry Grounded Transformers*, arXiv:2511.19971, CVPR Findings 2026.
- **DynamicVGGT:** *Learning Dynamic Point Maps for 4D Scene Reconstruction*, arXiv:2603.08254, CVPR 2026.

### Scene 02: Deep Bundle Adjustment & Geometric Grounding
- **GGPT:** *GGPT: Geometry-Grounded Point Transformer*, CVPR 2026 (ETH Zurich, TU Delft).
- **DeepBA:** Chui, Andrade-Loarca & Cremers, *Deep Bundle Adjustment*, Nov 2026 (TU Munich / MCML).
- **DMap:** *DMap: Efficient Dense Matching and Bundle Adjustment for Accurate 3D Reconstruction*, Sept 2026.
- **MegaSaM:** *Accurate, Fast, and Robust Structure and Motion from Casual Dynamic Videos*, 2024/2025 (Google DeepMind, UC Berkeley, UMich).
- **VGGSfM:** Wang et al., *Visual Geometry Grounded Deep Structure From Motion*, CVPR 2024.
- **MASt3R-SfM:** *MASt3R-SfM: A Fully-Integrated Solution for Unconstrained Structure-from-Motion*, 2025.
- **FlowMap:** *FlowMap: High-Quality Camera Poses, Intrinsics, and Depth via Gradient Descent*, 2024.

### Scene 03: Feed-Forward & Streaming 4D Gaussian Splatting
- **AnySplat:** Jiang et al., *AnySplat: Feed-forward 3D Gaussian Splatting from Unconstrained Views*, SIGGRAPH Asia 2025 / ACM TOG.
- **4DGT:** Xu et al., *4DGT: Learning a 4D Gaussian Transformer Using Real-World Monocular Videos*, arXiv:2506.08015, NeurIPS 2025 (Spotlight).
- **StreamSplat:** *StreamSplat: Online Feed-Forward Dynamic 3D Gaussian Splatting*, arXiv:2506.08862, ICLR 2026.
- **NoPo4D:** Balice et al., *No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos*, arXiv:2605.22190, NeurIPS 2026.
- **GGQR:** *Gaussian-Grounded Query Refinement for Feed-Forward 4DGS*, NeurIPS 2026.
- **ReMemSplat:** An et al., *ReMemSplat: Feed-Forward Long-Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval*, arXiv:2612.17335 (2026).
- **TracksTo4DGS:** *Feed-Forward 4D Gaussian Splatting from Dense Tracks*, arXiv 2025/2026.

### Scene 04: Feed-Forward 3D Tracking & Online Dynamic 3DGS Baselines
- **D4RT:** Google DeepMind, *Efficiently Reconstructing Dynamic Scenes One D4RT at a Time*, CVPR 2026.
- **MV-TAP:** *Tracking Any Point in Multi-View Videos*, arXiv:2512.02006, CVPR 2026.
- **MVTracker:** Rajič et al., *Multi-View 3D Point Tracking*, arXiv:2508.21060, ICCV 2025.
- **V-DPM:** Sucar et al., *4D Video Reconstruction with Dynamic Point Maps*, arXiv:2601.09499, CVPR 2026.
- **St4RTrack:** Feng et al., *St4RTrack: Simultaneous 4D Reconstruction and Tracking in the World*, arXiv:2504.13152, ICCV 2025.
- **SpatialTrackerV2:** *SpatialTrackerV2: 3D Point Tracking Made Easy*, ICCV 2025.
- **TAPIP3D:** *Tracking Any Point in Persistent 3D Geometry*, NeurIPS 2025.
- **AllTracker:** *AllTracker: Efficient Dense Point Tracking at High Resolution*, ICCV 2025.
- **Dynamic 3D Gaussians:** Luiten et al., *Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis*, 3DV 2024.
- **3DGStream & HiCoM:** Sun et al. (CVPR 2024) & *HiCoM: Hierarchical Coherent Motion* (2024).

### Human 01: Feed-Forward Multi-View Human 3DGS & Body Priors
- **GPS-Gaussian / GPS-Gaussian+:** Zheng et al., *Generalizable Pixel-Wise 3D Gaussian Splatting for Real-Time Human Novel View Synthesis*, CVPR 2024 / IEEE TPAMI 2025.
- **GHG:** Kwon et al., *Generalizable Human Gaussians for Sparse View Synthesis*, ECCV 2024.
- **RoGSplat:** *Learning Robust Generalizable Human Gaussian Splatting from Sparse Multi-View Images*, CVPR 2025.
- **LHM / LHM++:** *Large Animatable Human Reconstruction Model from Single / Pose-Free Images*, 2025–2026.
- **HumanGS:** Chatterjee, Laskar & Jawahar, *HumanGS: Real-Time Human Reconstruction and Animation using Feed-Forward Gaussian Splatting*, arXiv (April 2026).
- **SAM 3D Body / Fast SAM 3D Body:** Meta AI, *SAM 3D Body: Robust Full-Body Human Mesh Recovery with Momentum Human Rig* & *Fast SAM 3D Body* (2025–2026).
- **Tele360:** Tu et al., *Real-Time Feed-Forward Human Reconstruction from Sparse Unposed Cameras*, arXiv:2609.15032 (Sep 2026).
- **HiReFF:** Jiang et al., *High-Resolution Feedforward Human Reconstruction from Uncalibrated Sparse-View Video*, arXiv:2606.29333 (Jun 2026).

### Human 02: Canonical Correspondence
- **CEFFYL:** Guerrier et al., *CEFFYL: Modelling Deformable Object Shape for Improved Point Tracking*, arXiv:2612.11240 (Dec 2026).
- **DualPM:** Kaye et al., *Dual Posed-Canonical Point Maps for 3D Shape and Pose Reconstruction*, arXiv:2412.04464, CVPR 2025.
- **PointSt3R:** Guerrier et al., *Point Tracking through 3D Grounded Correspondence*, arXiv:2510.26443, WACV 2026.
- **NLF:** Sárándi & Pons-Moll, *Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation*, arXiv:2407.07532, NeurIPS 2024.
- **Dense4D:** Güler, *Dense4D: Pixel-Level 4D Human Correspondence*, arXiv:2610.22325 (Oct 2026).
- **Proteus:** *A Scalable Data Engine for Template-Aligned Clothed Humans*, arXiv:2611.40830 (Nov 2026).
