# Dynamic Gaussian Splatting Survey: Real-Time Zero-Shot Multi-View Human 4DGS & Tracking

This directory organizes research summaries and architectural analysis by **line of work** (subfolders `01_`–`05_`), targeting **fast, zero-shot reconstruction and explicit 3D tracking of dynamic 3D Gaussian Splats of human subjects from multiple camera angles—following the feed-forward VGGT paradigm, grounded by Deep BA / geometric priors, in real time, and without depth sensors**.

> **Full Synthesis & System Blueprints:** See [realtime_zeroshot_multiview_human_4dgs_tracking.md](./realtime_zeroshot_multiview_human_4dgs_tracking.md) for the complete technical analysis, bottleneck breakdown, dataset guide (`MVHumanNet++`, `DNA-Rendering`, `ActorsHQ`, `4D-Dress`), and 3 recommended system architectures tailored to `3dgs_track`.

---

## Master Index by Line of Work

### [01. VGGT-Family & Streaming Visual Geometry](./01_vggt_and_streaming_geometry/)
*Pose-free, depth-free, multi-view feed-forward transformers and their streaming/dynamic extensions.*

| Work | Venue / Year | Summary | Depth-Free | Streaming / Speed |
| :--- | :--- | :--- | :---: | :--- |
| [**VGGT**](./01_vggt_and_streaming_geometry/vggt.md) | CVPR 2025 | Unified feed-forward transformer predicting cameras, depth, pointmaps & tracks from $1\text{–}100+$ unposed RGB views. | Yes | <1s/batch (offline) |
| [**$\pi^3$ (Pi3)**](./01_vggt_and_streaming_geometry/pi3.md) | arXiv 2025 | Permutation-equivariant visual geometry learning eliminating VGGT's frame-0 reference bias (ideal for 360° rigs). | Yes | Batch feed-forward |
| [**StreamVGGT + Bounded-KV**](./01_vggt_and_streaming_geometry/streamvggt.md) | ICLR / arXiv 2026 | Causal KV-cached streaming VGGT plus tuning-free bounded-memory extensions (*XStreamVGGT*, *RetrieveVGGT*, *RegVGGT*). | Yes | Constant-memory streaming |
| [**CUT3R & TTT3R**](./01_vggt_and_streaming_geometry/cut3r_ttt3r.md) | 2025–2026 | Fixed-size persistent recurrent state (*CUT3R*) + confidence-weighted Test-Time Training (*TTT3R*) to prevent long-stream drift. | Yes | **~20 FPS** ($O(1)$ VRAM) |
| [**PAGE-4D & VGGT4D**](./01_vggt_and_streaming_geometry/page4d_vggt4d.md) | ICLR / CVPR-F 2026 | Attention-mining (*VGGT4D*) and dynamics-aware masking (*PAGE-4D*) to disentangle moving humans from static backgrounds. | Yes | Inherits VGGT |
| [**DynamicVGGT**](./01_vggt_and_streaming_geometry/dynamicvggt.md) | CVPR 2026 | Adds Motion-aware Temporal Attention + velocity-supervised Dynamic 3DGS head predicting current/future Dynamic Point Maps. | Yes (inf.) | Single forward pass |

---

### [02. Deep Bundle Adjustment & Geometric Grounding](./02_deep_ba_and_geometric_grounding/)
*Correcting VGGT hallucinations via dense matching, amortized/dense/dynamic BA, and 3D point-transformer grounding.*

| Work | Venue / Year | Summary | Dynamic-Safe | Speed / Scaling |
| :--- | :--- | :--- | :---: | :--- |
| [**GGPT**](./02_deep_ba_and_geometric_grounding/ggpt.md) | CVPR 2026 | Dense matching (RoMa) + lightweight BA + 3D Point Transformer residual refinement to correct VGGT hallucinations. | Static BA (needs human prior) | Init / async grounding |
| [**Deep BA Methods**](./02_deep_ba_and_geometric_grounding/deep_ba_methods.md) | 2024–2026 | *DeepBA* (amortized GNN), *DMap* (ms GPU Schur-complement dense BA on VGGT), *MegaSaM* (motion-masked BA), *VGGSfM*, *MASt3R-SfM*, *FlowMap*. | **Yes** (*MegaSaM*) | **ms** (*DMap*) / 18× vs COLMAP (*DeepBA*) |

---

### [03. Feed-Forward & Streaming 4D Gaussian Splatting (Template-Free)](./03_feedforward_and_streaming_4dgs/)
*Direct pixel-to-4DGS feed-forward models—no per-scene optimization and no parametric body template.*

| Work | Venue / Year | Summary | Multi-View | Tracking Mechanism |
| :--- | :--- | :--- | :---: | :--- |
| [**AnySplat**](./03_feedforward_and_streaming_4dgs/anysplat.md) | SIGGRAPH Asia 2025 | Pose-free, uncalibrated multi-view feed-forward 3DGS with voxel merging to suppress duplicate Gaussians (static init). | **Yes** | Static (frame-$t=0$ init) |
| [**4DGT**](./03_feedforward_and_streaming_4dgs/4dgt.md) | NeurIPS 2025 | Rolling-window 4D Gaussian Transformer trained on real-world videos using space-time Gaussians + velocity. | Partial | Short-horizon 4D velocity |
| [**NoPo4D**](./03_feedforward_and_streaming_4dgs/nopo4d.md) | NeurIPS 2026 | Unposed multi-view feed-forward 4DGS with optical-flow-supervised 2D+depth velocity decomposition (no depth/3D-flow GT). | **Yes** | Asymmetric 3D velocity |
| [**StreamSplat**](./03_feedforward_and_streaming_4dgs/streamsplat.md) | ICLR 2026 | Online causal streaming dynamic 3DGS (~1200× vs opt) with Voxel-Aligned Causal Cache (VACC) & bidirectional deformation. | Adaptable | Causal deformation + VACC |
| [**ReMemSplat**](./03_feedforward_and_streaming_4dgs/rememsplat.md) | arXiv Dec 2026 | Long-sequence streaming 3DGS using token memory retrieval to prevent drift and Gaussian duplication on revisited views. | Adaptable | Memory-retrieved spatial state |
| [**TracksTo4DGS**](./03_feedforward_and_streaming_4dgs/tracksto4dgs.md) | 2025–2026 | Decouples motion from appearance: frozen foundation 3D tracks + sparse trajectory bottleneck + Gaussian attribute decoder. | Extensible | **Explicit Lagrangian tracks** |

---

### [04. Zero-Shot / Feed-Forward Multi-View Human 3DGS & Stateful Body Priors](./04_human_3dgs_and_body_priors/)
*Human-specialized models leveraging SMPL/SMPL-X/MHR priors for stateful 3D representation, zero-drift tracking, and 30–60 FPS speed.*

| Work | Venue / Year | Summary | Depth-Free | Speed & Tracking |
| :--- | :--- | :--- | :---: | :--- |
| [**GPS-Gaussian / +**](./04_human_3dgs_and_body_priors/gps_gaussian.md) | CVPR 24 / TPAMI 25 | Pixel-aligned sparse-view human 3DGS lifted via stereo depth. High-res 2K rendering, but stereo-dependent and Eulerian. | **No** (stereo) | Real-time 2K (no tracks) |
| [**GHG**](./04_human_3dgs_and_body_priors/ghg.md) | ECCV 2024 | Regresses multi-scaffold human 3DGS in 2D SMPL UV space from sparse views without depth estimation. | Yes | Fast (SMPL UV scaffold) |
| [**RoGSplat**](./04_human_3dgs_and_body_priors/rogsplat.md) | CVPR 2025 | Sparse wide-baseline (4-cam) human 3DGS fusing pixel-level and voxel-level features onto SMPL prior points. | Yes | Fast feed-forward |
| [**LHM & LHM++**](./04_human_3dgs_and_body_priors/lhm.md) | 2025–2026 | Large Animatable Human Models reconstructing pose-free, depth-free 3DGS avatars from casual single/sparse RGB images. | **Yes** | Seconds init; RT LBS anim |
| [**HumanGS**](./04_human_3dgs_and_body_priors/humangs.md) | arXiv Apr 2026 | Depth-free sparse-view SMPL-X back-projection transformer; single-pass canonical 3DGS + **up to 60 FPS** zero-network LBS animation. | **Yes** | **Up to 60 FPS** (zero drift) |
| [**SAM 3D Body & Fast SAM 3D Body**](./04_human_3dgs_and_body_priors/fast_sam_3d_body.md) | 2025–2026 | Promptable MHR full-body mesh recovery accelerated **10.9× training-free** (~65 ms/frame) with >10,000× faster MHR→SMPL mapping. | **Yes** | **~15+ FPS** kinematic driver |

---

### [05. Feed-Forward 3D Tracking & Online Dynamic 3DGS Baselines](./05_3d_tracking_and_online_baselines/)
*Ultra-fast 3D point trackers and optimization-based multi-view 6-DOF dynamic 3DGS reference baselines.*

| Work | Venue / Year | Summary | Zero-Shot | Speed & Tracking |
| :--- | :--- | :--- | :---: | :--- |
| [**D4RT**](./05_3d_tracking_and_online_baselines/d4rt.md) | CVPR 2026 | Unified 4D transformer with independent space-time coordinate query decoding—**200+ FPS** (~9× faster than VGGT). | **Yes** | **200+ FPS** Lagrangian 3D tracks |
| [**St4RTrack**](./05_3d_tracking_and_online_baselines/st4rtrack.md) | ICCV 2025 | Simultaneous 4D reconstruction & dense world-space 3D point tracking via coupled temporal pointmaps. | Yes | Feed-forward pairwise + chain |
| [**SpatialTrackerV2, TAPIP3D & AllTracker**](./05_3d_tracking_and_online_baselines/spatialtrackerv2_tapip3d.md) | ICCV / NeurIPS 25 | World-space 3D motion decomposition (*SpatialTrackerV2*), 3D N2N occlusion attention (*TAPIP3D*), and compact dense tracking (*AllTracker*). | **Yes** | Fast windowed 2D/3D tracking |
| [**Dynamic 3DGS, 3DGStream & HiCoM**](./05_3d_tracking_and_online_baselines/dynamic_3dgs_3dgstream.md) | 3DV / CVPR 2024 | Multi-view RGB online optimization baselines achieving persistent 6-DOF Gaussian tracking (~200 FPS render, ~1–12s/frame opt). | **No** | Render-only RT (quality ceiling) |

---

## Quick Architectural Takeaway
- **Fastest path to 30–45 FPS zero-drift stateful 3D human tracking (Option 1):** [VGGT](./01_vggt_and_streaming_geometry/vggt.md) + [GGPT](./02_deep_ba_and_geometric_grounding/ggpt.md) / [DMap & MegaSaM](./02_deep_ba_and_geometric_grounding/deep_ba_methods.md)-style BA grounding ($t=0$ / async keyframes to fix hallucinations) + [HumanGS](./04_human_3dgs_and_body_priors/humangs.md) (stateful canonical 3DGS) + [Fast SAM 3D Body](./04_human_3dgs_and_body_priors/fast_sam_3d_body.md) (live RGB pose driver) + lightweight 3D residual head.
- **100% template-free VGGT-native streaming 4DGS (Option 2):** [StreamVGGT](./01_vggt_and_streaming_geometry/streamvggt.md) (bounded KV) + [StreamSplat](./03_feedforward_and_streaming_4dgs/streamsplat.md) (VACC) + [NoPo4D](./03_feedforward_and_streaming_4dgs/nopo4d.md) (flow-supervised velocity) + [D4RT](./05_3d_tracking_and_online_baselines/d4rt.md)-style query tracker.
- **Track-first decoupled 4DGS (Option 3):** [D4RT](./05_3d_tracking_and_online_baselines/d4rt.md) multi-view sparse anchor tracking + [TracksTo4DGS](./03_feedforward_and_streaming_4dgs/tracksto4dgs.md) attribute decoder initialized by [AnySplat](./03_feedforward_and_streaming_4dgs/anysplat.md).
