# `3dgs_track` — Project Summary & Brainstorming Ideas

> **Target Problem:** Fast, **zero-shot** reconstruction and **explicit 3D tracking** of dynamic 3D Gaussian Splats (4DGS) of **human subjects** from **multiple camera angles**, following the feed-forward **VGGT** paradigm, grounded by Deep BA / geometric priors, operating in **real time** ($\le 33\text{–}50\text{ ms}$) and **without depth sensors**.

---

## Ideas Index

1. [**01. Multi-Subject Dynamic Tracking & Lightweight 3D Gaussian Avatar Correction**](./01_multi_subject_lightweight_avatar_tracking.md)  
   Tracking multiple dynamic human subjects simultaneously and correcting their stateful 3D Gaussian avatars in lightweight, real-time manners (amortized BA grounding, canonical rig + sparse residual correction, and occlusion-aware multi-subject association).

---

## Project Context & Literature Synthesis

*(Condensed from the [human 4DGS system survey](../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md). Topics are indexed in the [survey root](../README.md).)*

### The Six Simultaneous Constraints
1. **Zero-Shot:** Single feed-forward / causal online pass on unseen identities, garments, and camera layouts (no per-sequence optimization).
2. **Real-Time:** $\le 33\text{–}50\text{ ms}$ end-to-end (20–30+ FPS), avoiding $O((V \cdot T)^2)$ attention and unbounded KV caches.
3. **Dynamic 3DGS Tracking:** Persistent Gaussian identities/trajectories across time (not flickering per-frame Eulerian splats).
4. **Human Subject:** Articulated limbs, self-occlusion, fast motion, plus non-rigid cloth/hair.
5. **Multi-View:** Fusing $V$ RGB angles without "double-shell" duplicate Gaussians.
6. **Depth-Free:** RGB-only at inference (no depth sensors or brittle stereo depth bottlenecks).

### Related Work by Track
| Topic | Representative Works | Core Takeaway for `3dgs_track` |
| :--- | :--- | :--- |
| **Scene 00. Preprocessing & Sensor Sync** | *Egocentric photoreal reconstruction*, *Gaussian Splatting on the Move*, *Twist-n-Sync*, *SyncTrack4D* | Fix frame times first, then model rolling shutter and blur through a continuous-time trajectory. Separate cameras filming a person can be synchronized from the person's motion. |
| **Scene 01. VGGT & Streaming Geometry** | *VGGT*, *$\pi^3$*, *StreamVGGT* (*XStreamVGGT* / *RetrieveVGGT* / *RegVGGT*), *CUT3R* / *TTT3R*, *VGGT4D*, *PAGE-4D*, *DynamicVGGT* | Pose-free, depth-free multi-view backbone; bounded-KV or recurrent state for $O(1)$ streaming; attention-mining / dynamic masking to separate moving humans from static background. |
| **Scene 02. Deep BA & Geometric Grounding** | *GGPT*, *DeepBA*, *DMap*, *MegaSaM*, *VGGSfM*, *MASt3R-SfM* | Corrects VGGT geometric hallucinations via dense matching + BA + 3D point-transformer residuals (*GGPT*), amortized GNN BA (*DeepBA*), ms GPU Schur-complement BA (*DMap*), and motion-masked BA (*MegaSaM*). |
| **Scene 03. Feed-Forward & Streaming 4DGS** | *AnySplat*, *4DGT*, *NoPo4D*, *StreamSplat*, *ReMemSplat*, *TracksTo4DGS* | Voxel merging (*AnySplat*, *StreamSplat* VACC) prevents duplicate Gaussians; optical-flow-supervised velocity (*NoPo4D*) avoids 3D flow GT; decoupling tracks from appearance (*TracksTo4DGS*) boosts zero-shot generalization. |
| **Scene 04. Fast 3D Tracking & Baselines** | *D4RT*, *St4RTrack*, *SpatialTrackerV2*, *TAPIP3D*, *AllTracker*, *3DGStream* | *D4RT* achieves **200+ FPS** via independent space-time coordinate query decoding; *3DGStream* / *Dynamic 3DGS* serve as offline/optimization quality ceilings. |
| **Human 01. Human 3DGS & Body Priors** | *HumanGS*, *LHM* / *LHM++*, *RoGSplat*, *GHG*, *Fast SAM 3D Body* | Canonical SMPL-X/MHR back-projection + LBS animation hits up to **60 FPS** with zero drift (*HumanGS*); *Fast SAM 3D Body* provides ~10.9× faster RGB-only kinematic driving. |
| **Human 02. Canonical Correspondence** | *NLF*, *Dense4D*, *CEFFYL* | *CEFFYL* lifts RGB pixels into a shared **amodal 4-layer canonical 3D space + 64-D descriptors** without a test-time mesh fitter, but at ~5 FPS and animal-trained, so *NLF* and *Dense4D* rank above it for humans ([ranking](../human_recon/02_canonical_correspondence/canonical_correspondence_line.md)). |

### Key Theoretical Insights
* **Tracking Hierarchy (L0 $\to$ L3):** L0 (Eulerian per-frame) flickers; L1 (short-horizon velocity) loses long-term ID; L2 (Lagrangian 3D tracks) can drift under long occlusion. **L3 (Canonical Rig + Non-Rigid Residual)** paired with **L2 (Sparse 3D Query Tracking)** for loose cloth/props gives zero skeletal drift under 360° self-occlusion while capturing non-rigid dynamics.
* **Amortizing BA Grounding via Stateful 3D Avatars:** Running dense matching + BA every frame is too slow for 30+ FPS. Instead, run VGGT + BA grounding (*GGPT* / *DeepBA* / *DMap*) at $t=0$ or async keyframes to lock poses/scale and remove VGGT hallucinations, while keeping a **persistent stateful 3D avatar** in the live loop rather than stateless per-frame 2D depth/pointmaps.

### Three Candidate System Blueprints
1. **Option 1 (Fastest path to 33–45 FPS):** VGGT ($t=0$ + BA grounding) + *Fast SAM 3D Body* (live MHR/SMPL-X pose) + *HumanGS*-style canonical 3DGS + sparse multi-view residual motion head ($\Delta\mathbf{x}, \Delta\mathbf{q}$) + 3DGS / RaDe-GS rasterizer.
2. **Option 2 (100% Template-Free, 15–25 FPS):** Streaming multi-view VGGT (bounded KV / VACC) + *NoPo4D* velocity / *D4RT*-style query tracker + confidence-gated fusion.
3. **Option 3 (Track-First Decoupled):** Multi-view *D4RT* sparse anchors (200+ FPS) + *AnySplat* $t=0$ init + k-NN skinning & lightweight attribute refiner.

### Current Workspace Building Blocks
* **Data & Dataloader:** [src/download_mvhumannet.py](../../src/download_mvhumannet.py), [experiments/human_avatar/studies/mvhumannet/mvhumannet_dataloader.ipynb](../../experiments/human_avatar/studies/mvhumannet/mvhumannet_dataloader.ipynb) (`MVHumanNet++`).
* **Geometry & BA:** [src/frontend_vggt.py](../../src/frontend_vggt.py), [src/ba_sync.py](../../src/ba_sync.py), and [src/deepba/](../../src/deepba/) (`DeepBA` reproduction & improvements).
* **Third-Party:** `vggt`, `vggt_omega`, `ggpt`, `sam-3d-body`, `RaDe-GS`, `CEFFYL` in [third_party/](../../third_party/).
