# Human 01: Zero-Shot / Feed-Forward Human 3DGS & Stateful Body Priors

> **Role in `3dgs_track`:** Human-specialized feed-forward 3DGS models and real-time RGB kinematic drivers leveraging SMPL / SMPL-X / MHR priors for zero-drift tracking and 30–60 FPS animation.

[Survey Root](../../README.md) | [Human track](../README.md) | [Human 4DGS system survey](../realtime_zeroshot_multiview_human_4dgs_tracking.md)

---

## Papers in This Topic

| Work | Venue / Year | Summary | Depth-Free | Speed & Tracking |
| :--- | :--- | :--- | :---: | :--- |
| [**GPS-Gaussian / +**](./gps_gaussian.md) | CVPR 24 / TPAMI 25 | Pixel-aligned sparse-view human 3DGS lifted via stereo depth. High-res 2K rendering, but stereo-dependent and Eulerian. | **No** (stereo) | Real-time 2K (no tracks) |
| [**GHG**](./ghg.md) | ECCV 2024 | Regresses multi-scaffold human 3DGS in 2D SMPL UV space from sparse views without depth estimation. | Yes | Fast (SMPL UV scaffold) |
| [**RoGSplat**](./rogsplat.md) | CVPR 2025 | Sparse wide-baseline (4-cam) human 3DGS fusing pixel-level and voxel-level features onto SMPL prior points. | Yes | Fast feed-forward |
| [**LHM & LHM++**](./lhm.md) | 2025–2026 | Large Animatable Human Models reconstructing pose-free, depth-free 3DGS avatars from casual single/sparse RGB images. | **Yes** | Seconds init; RT LBS anim |
| [**HumanGS**](./humangs.md) | arXiv Apr 2026 | Depth-free sparse-view SMPL-X back-projection transformer; single-pass canonical 3DGS + **up to 60 FPS** zero-network LBS animation. | **Yes** | **Up to 60 FPS** (zero drift) |
| [**SAM 3D Body & Fast SAM 3D Body**](./fast_sam_3d_body.md) | 2025–2026 | Promptable MHR full-body mesh recovery accelerated **10.9× training-free** (~65 ms/frame) with >10,000× faster MHR→SMPL mapping. | **Yes** | **~15+ FPS** kinematic driver |

---

## Key Takeaways
1. **Stateful Canonical Rig = Zero Drift (L3):** *HumanGS* and *LHM++* avoid per-frame re-splatting by predicting a canonical 3DGS avatar once and driving it via LBS—maintaining exact Gaussian IDs across 360° self-occlusions.
2. **Depth-Free Back-Projection:** Instead of stereo depth (*GPS-Gaussian*), *HumanGS* and *RoGSplat* project body-prior vertices into each RGB view to sample multi-scale features.
3. **Live RGB Kinematic Driver:** *Fast SAM 3D Body* ([third_party/sam-3d-body](../../../third_party/sam-3d-body)) provides occlusion-robust Momentum Human Rig (MHR) poses from RGB alone.
