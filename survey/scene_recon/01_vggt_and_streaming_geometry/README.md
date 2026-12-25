# Scene 01: VGGT-Family & Streaming Visual Geometry

> **Role in `3dgs_track`:** Pose-free, depth-free, multi-view feed-forward geometry backbones and their streaming / dynamic extensions.

[Survey Root](../../README.md) | [Scene track](../README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

---

## Papers in This Topic

| Work | Venue / Year | Summary | Depth-Free | Streaming / Speed |
| :--- | :--- | :--- | :---: | :--- |
| [**VGGT**](./vggt.md) | CVPR 2025 | Unified feed-forward transformer predicting cameras, depth, pointmaps & tracks from $1\text{–}100+$ unposed RGB views. | Yes | <1s/batch (offline) |
| [**$\pi^3$ (Pi3)**](./pi3.md) | arXiv 2025 | Permutation-equivariant visual geometry learning eliminating VGGT's frame-0 reference bias (ideal for 360° rigs). | Yes | Batch feed-forward |
| [**StreamVGGT + Bounded-KV**](./streamvggt.md) | ICLR / arXiv 2026 | Causal KV-cached streaming VGGT plus tuning-free bounded-memory extensions (*XStreamVGGT*, *RetrieveVGGT*, *RegVGGT*). | Yes | Constant-memory streaming |
| [**CUT3R & TTT3R**](./cut3r_ttt3r.md) | 2025–2026 | Fixed-size persistent recurrent state (*CUT3R*) + confidence-weighted Test-Time Training (*TTT3R*) to prevent long-stream drift. | Yes | **~20 FPS** ($O(1)$ VRAM) |
| [**PAGE-4D & VGGT4D**](./page4d_vggt4d.md) | ICLR / CVPR-F 2026 | Attention-mining (*VGGT4D*) and dynamics-aware masking (*PAGE-4D*) to disentangle moving humans from static backgrounds. | Yes | Inherits VGGT |
| [**DynamicVGGT**](./dynamicvggt.md) | CVPR 2026 | Adds Motion-aware Temporal Attention + velocity-supervised Dynamic 3DGS head predicting current/future Dynamic Point Maps. | Yes (inf.) | Single forward pass |

---

## Key Takeaways
1. **Pose-Free Multi-View Triangulation:** *VGGT* and *$\pi^3$* replace external stereo depth and calibrated SfM with alternating intra-view / cross-view attention, handling wide camera baselines ($45^\circ\text{–}90^\circ$).
2. **Breaking Quadratic $O((V \cdot T)^2)$ Attention:** *StreamVGGT* + *XStreamVGGT* / *RetrieveVGGT* / *RegVGGT* bound KV memory for live streams, while *CUT3R* / *TTT3R* compress history into an $O(1)$ recurrent state (~20 FPS).
3. **Disentangling Moving Humans:** *PAGE-4D* and *VGGT4D* prevent moving humans from corrupting static background / camera pose estimation, while *DynamicVGGT* adds explicit motion-aware temporal attention and dynamic point maps.
