# Scene 03: Feed-Forward & Streaming 4D Gaussian Splatting (Template-Free)

> **Role in `3dgs_track`:** Direct pixel-to-4DGS feed-forward models without per-scene optimization and without parametric human body templates.

[Survey Root](../../README.md) | [Scene track](../README.md) | [Human 4DGS system survey](../../human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md)

---

## Papers in This Topic

| Work | Venue / Year | Summary | Multi-View | Tracking Mechanism |
| :--- | :--- | :--- | :---: | :--- |
| [**AnySplat**](./anysplat.md) | SIGGRAPH Asia 2025 | Pose-free, uncalibrated multi-view feed-forward 3DGS with voxel merging to suppress duplicate Gaussians (static init). | **Yes** | Static (frame-$t=0$ init) |
| [**4DGT**](./4dgt.md) | NeurIPS 2025 | Rolling-window 4D Gaussian Transformer trained on real-world videos using space-time Gaussians + velocity. | Partial | Short-horizon 4D velocity |
| [**NoPo4D**](./nopo4d.md) | NeurIPS 2026 | Unposed multi-view feed-forward 4DGS with optical-flow-supervised 2D+depth velocity decomposition (no depth/3D-flow GT). | **Yes** | Asymmetric 3D velocity |
| [**StreamSplat**](./streamsplat.md) | ICLR 2026 | Online causal streaming dynamic 3DGS (~1200× vs opt) with Voxel-Aligned Causal Cache (VACC) & bidirectional deformation. | Adaptable | Causal deformation + VACC |
| [**ReMemSplat**](./rememsplat.md) | arXiv Dec 2026 | Long-sequence streaming 3DGS using token memory retrieval to prevent drift and Gaussian duplication on revisited views. | Adaptable | Memory-retrieved spatial state |
| [**TracksTo4DGS**](./tracksto4dgs.md) | 2025–2026 | Decouples motion from appearance: frozen foundation 3D tracks + sparse trajectory bottleneck + Gaussian attribute decoder. | Extensible | **Explicit Lagrangian tracks** |

---

## Key Takeaways
1. **Suppressing Multi-View Duplicate Gaussians:** *AnySplat*'s voxel merging and *StreamSplat*'s Voxel-Aligned Causal Cache (VACC) prevent "double-shell" artifacts when fusing multiple views or streaming frames.
2. **Depth-Free & 3D-Flow-Free Motion Supervision:** *NoPo4D* decomposes 3D velocity into 2D image-plane + depth-axis shifts supervised by pseudo-GT optical flow.
3. **Decoupling Tracking from Appearance:** *TracksTo4DGS* demonstrates that driving a lightweight Gaussian attribute decoder from explicit 3D trajectories generalizes far better zero-shot than learning motion purely from photometric losses.
