# `3dgs_track` Research Survey

Literature notes for `3dgs_track`, in two tracks:

- **[Scene reconstruction](./scene_recon/README.md):** cameras, geometry, Gaussians and tracks for any content. No body model.
- **[Human reconstruction](./human_recon/README.md):** methods that use a body model or a canonical human surface, plus human datasets and the design of the project's target system.

The project's target is real-time, zero-shot, depth-free 4DGS tracking of **people** from several cameras. The scene track supplies the parts that system builds on: camera calibration, a common world scale, first-frame geometry and general point tracking.

| Topic | Focus | Main works |
| :--- | :--- | :--- |
| [**Scene 00** Preprocessing & sensor sync](./scene_recon/00_preprocessing_and_sensor_sync/README.md) | Time offsets, rolling shutter, blur, vibration, and combining headset, depth and IMU data | *Egocentric photoreal reconstruction*, *Gaussian Splatting on the Move*, *Twist-n-Sync*, *Kalibr* |
| [**Scene 01** VGGT & streaming geometry](./scene_recon/01_vggt_and_streaming_geometry/README.md) | Cameras and point maps from unposed RGB, in batch or streaming | *VGGT*, *Pi3*, *StreamVGGT*, *CUT3R* / *TTT3R*, *PAGE-4D* |
| [**Scene 02** Deep BA & geometric grounding](./scene_recon/02_deep_ba_and_geometric_grounding/README.md) | Correcting feed-forward geometry with matching and bundle adjustment | *GGPT*, *DMap*, *DeepBA*, *MegaSaM* |
| [**Scene 03** Feed-forward & streaming 4DGS](./scene_recon/03_feedforward_and_streaming_4dgs/README.md) | Template-free Gaussians from pixels, static and dynamic | *AnySplat*, *NoPo4D*, *StreamSplat*, *TracksTo4DGS* |
| [**Scene 04** 3D tracking & online baselines](./scene_recon/04_3d_tracking_and_online_baselines/README.md) | General 3D point trackers, per-scene optimization baselines | *D4RT*, *St4RTrack*, *SpatialTrackerV2*, *3DGStream* |
| [**Human 01** Human 3DGS & body priors](./human_recon/01_human_3dgs_and_body_priors/README.md) | Feed-forward human avatars and live body pose | *HumanGS*, *LHM++*, *RoGSplat*, *Fast SAM 3D Body* |
| [**Human 02** Canonical correspondence](./human_recon/02_canonical_correspondence/README.md) | Pixels to a shared canonical surface, for persistent identity | *NLF*, *Dense4D*, *CEFFYL* |

**Where a new note goes:** if the method needs a body model, a canonical body surface or human-only training, it goes in the human track. Otherwise it goes in the scene track, even if it is demonstrated on people.

## Also Here

- **System design:** [human 4DGS system survey](./human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md), with the bottleneck analysis, three architectures, datasets and metrics
- **Ideas:** [ideas/README.md](./ideas/README.md)
- **Datasets:** [MVHumanNet++ links](./human_recon/datasets/MVHumanNet++.txt)
