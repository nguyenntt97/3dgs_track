# Human 02: Canonical Correspondence

> **Role in `3dgs_track`:** Maps pixels to a shared canonical surface, so a body point keeps its identity through deformation and self-occlusion.

[Survey Root](../../README.md) | [Human track](../README.md) | [Human 4DGS system survey](../realtime_zeroshot_multiview_human_4dgs_tracking.md)

---

## Papers in This Topic

| Work | Venue / Year | Summary | Zero-Shot | Speed & Tracking |
| :--- | :--- | :--- | :---: | :--- |
| [**CEFFYL**](./ceffyl.md) | arXiv Dec 2026 | Maps RGB pixels to shared **amodal 4-layer canonical 3D shape + 64-D descriptors** via VGGT blocks + memory adapter. | Category-level | Canonical 3D corresp. (no test-time rig) |
| [**CEFFYL's line: NLF, Dense4D, MV-TAP, Tele360 et al.**](./canonical_correspondence_line.md) | 2024–2026 | Canonical-correspondence works around CEFFYL, **ranked for `3dgs_track`**. Top pick: *NLF* (query canonical body points live); *Dense4D* as offline teacher. | Mostly | NLF-S **79–410 FPS**; CEFFYL ~5 FPS |

CEFFYL itself is trained on animals. It is filed here because canonical shape is what a human tracker would reuse from it.

---

## Key Takeaways
1. **Amodal Canonical Tracking (*CEFFYL*, [third_party/CEFFYL](../../../third_party/CEFFYL)):** Distilling canonical shape into a VGGT-style network + `TemporalMemoryAdapter` + 64-D descriptors enables correspondence that is robust to *self*-occlusion without a mesh fitter at inference. At ~5 FPS and animal-trained, it is an async component, not a live driver; see the [candidate ranking](./canonical_correspondence_line.md).
