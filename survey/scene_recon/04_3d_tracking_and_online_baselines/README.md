# Scene 04: Feed-Forward 3D Tracking & Online Dynamic 3DGS Baselines

> **Role in `3dgs_track`:** General, template-free 3D point trackers plus optimization-based multi-view 6-DOF dynamic 3DGS quality baselines.

[Survey Root](../../README.md) | [Scene track](../README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

---

## Papers in This Topic

| Work | Venue / Year | Summary | Zero-Shot | Speed & Tracking |
| :--- | :--- | :--- | :---: | :--- |
| [**D4RT**](./d4rt.md) | CVPR 2026 | Unified 4D transformer with independent space-time coordinate query decoding—**200+ FPS** (~9× faster than VGGT). | **Yes** | **200+ FPS** Lagrangian 3D tracks |
| [**St4RTrack**](./st4rtrack.md) | ICCV 2025 | Simultaneous 4D reconstruction & dense world-space 3D point tracking via coupled temporal pointmaps. | Yes | Feed-forward pairwise + chain |
| [**SpatialTrackerV2, TAPIP3D & AllTracker**](./spatialtrackerv2_tapip3d.md) | ICCV / NeurIPS 25 | World-space 3D motion decomposition (*SpatialTrackerV2*), 3D N2N occlusion attention (*TAPIP3D*), and compact dense tracking (*AllTracker*). | **Yes** | Fast windowed 2D/3D tracking |
| [**Dynamic 3DGS, 3DGStream & HiCoM**](./dynamic_3dgs_3dgstream.md) | 3DV / CVPR 2024 | Multi-view RGB online optimization baselines achieving persistent 6-DOF Gaussian tracking (~200 FPS render, ~1–12s/frame opt). | **No** | Render-only RT (quality ceiling) |

---

## Key Takeaways
1. **Sparse Query Decoding (*D4RT*):** Decoding only queried 3D control anchors rather than dense pixel maps unlocks **200+ FPS** tracking.
2. **Quality Ceilings:** *Dynamic 3DGS*, *3DGStream*, and *HiCoM* define the multi-view 6-DOF tracking quality ceiling for benchmarking zero-shot feed-forward methods.

Trackers built on a canonical body or object shape (*CEFFYL*, *NLF*, *Dense4D*) are in [Human 02](../../human_recon/02_canonical_correspondence/README.md).
