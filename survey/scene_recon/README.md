# Scene Reconstruction

Methods that recover cameras, geometry, Gaussians or tracks for any content, without a body model.

[Survey Root](../README.md) | [Human track](../human_recon/README.md)

## Topics

| Topic | Question it answers |
| :--- | :--- |
| [**00** Preprocessing & sensor sync](./00_preprocessing_and_sensor_sync/README.md) | How do I turn a raw multi-device recording into correctly timed, usable input? |
| [**01** VGGT & streaming geometry](./01_vggt_and_streaming_geometry/README.md) | How do I get cameras and point maps from unposed RGB, in one pass or as a stream? |
| [**02** Deep BA & geometric grounding](./02_deep_ba_and_geometric_grounding/README.md) | How do I make that geometry accurate? |
| [**03** Feed-forward & streaming 4DGS](./03_feedforward_and_streaming_4dgs/README.md) | How do I get renderable Gaussians without per-scene optimization? |
| [**04** 3D tracking & online baselines](./04_3d_tracking_and_online_baselines/README.md) | How do I follow points over time, and what quality does per-scene optimization reach? |

## Static or Dynamic

| Stage | Static scene | Dynamic scene |
| :--- | :--- | :--- |
| **Preprocessing** | Rigid rig: [gyro or bundle-adjustment sync](./00_preprocessing_and_sensor_sync/time_sync.md), [shutter and blur](./00_preprocessing_and_sensor_sync/shutter_blur_vibration.md) | Separate cameras: [sync from the subject's motion](./00_preprocessing_and_sensor_sync/time_sync.md) |
| **Cameras & geometry** | [VGGT](./01_vggt_and_streaming_geometry/vggt.md), [Pi3](./01_vggt_and_streaming_geometry/pi3.md); streaming: [StreamVGGT](./01_vggt_and_streaming_geometry/streamvggt.md), [CUT3R / TTT3R](./01_vggt_and_streaming_geometry/cut3r_ttt3r.md) | [PAGE-4D / VGGT4D](./01_vggt_and_streaming_geometry/page4d_vggt4d.md) (separate moving content), [DynamicVGGT](./01_vggt_and_streaming_geometry/dynamicvggt.md) |
| **Refinement** | [GGPT](./02_deep_ba_and_geometric_grounding/ggpt.md), [DMap, DeepBA, VGGSfM, MASt3R-SfM](./02_deep_ba_and_geometric_grounding/deep_ba_methods.md) | [MegaSaM](./02_deep_ba_and_geometric_grounding/deep_ba_methods.md) (motion-masked BA) |
| **Gaussians** | [AnySplat](./03_feedforward_and_streaming_4dgs/anysplat.md); long sequences: [ReMemSplat](./03_feedforward_and_streaming_4dgs/rememsplat.md) | [NoPo4D](./03_feedforward_and_streaming_4dgs/nopo4d.md), [4DGT](./03_feedforward_and_streaming_4dgs/4dgt.md), [StreamSplat](./03_feedforward_and_streaming_4dgs/streamsplat.md), [TracksTo4DGS](./03_feedforward_and_streaming_4dgs/tracksto4dgs.md) |
| **Tracks** | – | [D4RT](./04_3d_tracking_and_online_baselines/d4rt.md), [St4RTrack](./04_3d_tracking_and_online_baselines/st4rtrack.md), [SpatialTrackerV2 / TAPIP3D](./04_3d_tracking_and_online_baselines/spatialtrackerv2_tapip3d.md) |
| **Per-scene optimization** | – | [Dynamic 3DGS, 3DGStream, HiCoM](./04_3d_tracking_and_online_baselines/dynamic_3dgs_3dgstream.md) |

## What the Notes Say Together

1. **Feed-forward geometry needs correcting.** VGGT gives cameras and points in under a second but has no explicit multi-view constraint. Matching plus bundle adjustment supplies one, and is too slow to run on every frame.
2. **Most accurate refinement assumes a static scene.** GGPT, DMap and DeepBA all do. Moving content has to be masked out first, as MegaSaM and PAGE-4D do.
3. **Persistent identity is the open gap.** Feed-forward 4DGS mostly predicts short-horizon velocity. Explicit tracks (TracksTo4DGS, D4RT) come closest without a template.
4. **All of it assumes correct timing.** One pose per image and synchronized views are taken for granted. On our own recording, [fixing frame times](./00_preprocessing_and_sensor_sync/oic_5f_ais.md) cut the GoPro reprojection error by 40%.

## What the Human Track Takes from Here

- Synchronized cameras (00)
- Camera poses, intrinsics and world scale at $t=0$ or on keyframes (01 + 02)
- Masks that separate moving people from the background (01)
- Voxel merging against duplicate Gaussians, and tracked anchors for cloth and props (03 + 04)

## In This Repo

- [src/quest_to_radegs.py](../../src/quest_to_radegs.py), [src/filter_blur.py](../../src/filter_blur.py), [src/eval_alignment.py](../../src/eval_alignment.py): Quest + GoPro preprocessing and its image-based check
- [src/frontend_vggt.py](../../src/frontend_vggt.py), [src/ba_sync.py](../../src/ba_sync.py): VGGT front end and bundle adjustment for the Quest + GoPro rig
- [src/deepba/](../../src/deepba/): DeepBA reproduction
- [experiments/static_scene/studies/dmap_vs_ggpt/](../../experiments/static_scene/studies/dmap_vs_ggpt/README.md): DMap and GGPT on the same scenes with one scorer
