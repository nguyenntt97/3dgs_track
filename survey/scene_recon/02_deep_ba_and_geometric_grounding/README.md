# Scene 02: Deep Bundle Adjustment & Geometric Grounding

> **Role in `3dgs_track`:** Correcting feed-forward VGGT geometric hallucinations via dense matching, learned/parallel BA, motion-masked BA, and 3D point-transformer residual refinement.

[Survey Root](../../README.md) | [Scene track](../README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

---

## Papers in This Topic

| Work | Venue / Year | Summary | Dynamic-Safe | Speed / Scaling |
| :--- | :--- | :--- | :---: | :--- |
| [**GGPT**](./ggpt.md) | CVPR 2026 | Dense matching (RoMa) + lightweight BA + 3D Point Transformer residual refinement to correct VGGT hallucinations. | Static BA (needs human prior) | Init / async grounding |
| [**Deep BA Methods**](./deep_ba_methods.md) | 2024–2026 | *DeepBA* (amortized GNN BA), *DMap* (ms GPU Schur-complement dense BA on VGGT), *MegaSaM* (motion-masked BA), *VGGSfM*, *MASt3R-SfM*, *FlowMap*. | **Yes** (*MegaSaM*) | **ms** (*DMap*) / 18× vs COLMAP (*DeepBA*) |

---

## Key Takeaways
1. **Amortize BA to $t=0$ / Async Keyframes:** Pure feed-forward VGGT lacks explicit epipolar constraints and can hallucinate geometry. Running *GGPT* / *DeepBA* / *DMap* once at $t=0$ (or asynchronously) locks camera poses and canonical scale without paying per-frame BA latency in the 30+ FPS loop.
2. **Dynamic-Safe Camera Grounding:** *MegaSaM*-style pixel-wise motion/uncertainty masks (or *PAGE-4D* dynamic masks) downweight moving humans so camera pose BA remains accurate in multi-person scenes.
3. **Workspace Integration:** Actively explored in [src/deepba/](../../../src/deepba/), [src/ba_sync.py](../../../src/ba_sync.py), and [third_party/ggpt](../../../third_party/ggpt).
