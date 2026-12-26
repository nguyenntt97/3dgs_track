# Human Reconstruction

Methods that use a body model (SMPL, SMPL-X, MHR) or a canonical human surface, and the design of the project's target system: real-time, zero-shot, depth-free 4DGS tracking of people from several RGB cameras.

[Survey Root](../README.md) | [Scene track](../scene_recon/README.md)

## Topics

| Topic | Question it answers |
| :--- | :--- |
| [**01** Human 3DGS & body priors](./01_human_3dgs_and_body_priors/README.md) | How do I get an animatable Gaussian avatar, and a live body pose to drive it? |
| [**02** Canonical correspondence](./02_canonical_correspondence/README.md) | How does a body point keep its identity through deformation and occlusion? |
| [**System survey**](./realtime_zeroshot_multiview_human_4dgs_tracking.md) | How do the parts combine, on which data, and how is it measured? |

## By Role in the System

| Role | Candidates |
| :--- | :--- |
| **Avatar at $t=0$** | [HumanGS](./01_human_3dgs_and_body_priors/humangs.md), [LHM / LHM++](./01_human_3dgs_and_body_priors/lhm.md), [RoGSplat](./01_human_3dgs_and_body_priors/rogsplat.md), [GHG](./01_human_3dgs_and_body_priors/ghg.md) |
| **Live driver** | [Fast SAM 3D Body](./01_human_3dgs_and_body_priors/fast_sam_3d_body.md), or [NLF](./02_canonical_correspondence/canonical_correspondence_line.md) |
| **Re-anchoring and offline teacher** | [Dense4D](./02_canonical_correspondence/canonical_correspondence_line.md) (code not released), [CEFFYL](./02_canonical_correspondence/ceffyl.md) (needs retraining on people) |
| **Per-frame baselines, no Gaussian identity** | [GPS-Gaussian / +](./01_human_3dgs_and_body_priors/gps_gaussian.md) (needs stereo depth), [Tele360](./02_canonical_correspondence/canonical_correspondence_line.md) |
| **Cameras and world scale** | From the scene track: [VGGT](../scene_recon/01_vggt_and_streaming_geometry/vggt.md) + [BA grounding](../scene_recon/02_deep_ba_and_geometric_grounding/README.md) |

## Quick Architectural Takeaway

- **Fastest path to 30–45 FPS zero-drift stateful 3D human tracking (Option 1):** [VGGT](../scene_recon/01_vggt_and_streaming_geometry/vggt.md) + [GGPT](../scene_recon/02_deep_ba_and_geometric_grounding/ggpt.md) / [DMap & MegaSaM](../scene_recon/02_deep_ba_and_geometric_grounding/deep_ba_methods.md)-style BA grounding ($t=0$ / async keyframes to fix hallucinations) + [HumanGS](./01_human_3dgs_and_body_priors/humangs.md) (stateful canonical 3DGS) + [Fast SAM 3D Body](./01_human_3dgs_and_body_priors/fast_sam_3d_body.md) (live RGB pose driver) + lightweight 3D residual head.
- **100% template-free VGGT-native streaming 4DGS (Option 2):** [StreamVGGT](../scene_recon/01_vggt_and_streaming_geometry/streamvggt.md) (bounded KV) + [StreamSplat](../scene_recon/03_feedforward_and_streaming_4dgs/streamsplat.md) (VACC) + [NoPo4D](../scene_recon/03_feedforward_and_streaming_4dgs/nopo4d.md) (flow-supervised velocity) + [D4RT](../scene_recon/04_3d_tracking_and_online_baselines/d4rt.md)-style query tracker.
- **Track-first decoupled 4DGS (Option 3):** [D4RT](../scene_recon/04_3d_tracking_and_online_baselines/d4rt.md) multi-view sparse anchor tracking + [TracksTo4DGS](../scene_recon/03_feedforward_and_streaming_4dgs/tracksto4dgs.md) attribute decoder initialized by [AnySplat](../scene_recon/03_feedforward_and_streaming_4dgs/anysplat.md).

## In This Repo

- [src/option1/](../../src/option1/), [src/train_option1.py](../../src/train_option1.py), [src/infer_option1.py](../../src/infer_option1.py): Option 1
- [src/download_mvhumannet.py](../../src/download_mvhumannet.py), [datasets/MVHumanNet++.txt](./datasets/MVHumanNet++.txt), [dataloader notebook](../../experiments/human_avatar/studies/mvhumannet/mvhumannet_dataloader.ipynb): MVHumanNet++
- [Idea 01](../ideas/01_multi_subject_lightweight_avatar_tracking.md): several people at once, with lightweight avatar correction
