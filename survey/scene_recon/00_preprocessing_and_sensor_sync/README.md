# Scene 00: Capture Preprocessing & Sensor Synchronization

> **Role in `3dgs_track`:** Everything between the raw recording and the first bundle adjustment: one clock for all sensors, the right pose for every image row, usable frames, and depth / IMU / RGB in one coordinate frame.

[Survey Root](../../README.md) | [Scene track](../README.md)

---

## Notes in This Topic

| Note | Question it answers |
| :--- | :--- |
| [**Time synchronization**](./time_sync.md) | When was each frame really taken, across devices with separate clocks? |
| [**Shutter, blur and vibration**](./shutter_blur_vibration.md) | How did the camera move *within* a frame, and what do I do about shake? |
| [**Multimodal capture**](./multimodal_capture.md) | How do I combine headset poses, RGB, depth and IMU that run at different rates? |
| [**Our data: `oic_5f_ais`**](./oic_5f_ais.md) | What is wrong with our own Quest + GoPro recording, and in what order should it be fixed? |

## Main Works

| Work | Venue / Year | Handles | Needs |
| :--- | :--- | :--- | :--- |
| [**Photoreal Scene Reconstruction from an Egocentric Device**](./multimodal_capture.md) | SIGGRAPH 2025 | Rolling shutter, time offsets, online calibration, exposure | Headset with IMU. **Tested on a Quest 3** |
| [**Gaussian Splatting on the Move**](./shutter_blur_vibration.md) | ECCV 2024 | Blur + rolling shutter inside 3DGS | Velocities from visual-inertial odometry |
| [**Casual3DHDR**](./shutter_blur_vibration.md) | ACM MM 2025 | Blur + changing exposure, one spline for the whole video | RGB video only |
| [**TRGS-SLAM**](./shutter_blur_vibration.md) | arXiv 2026 | Blur + rolling shutter, IMU fused directly with the 3DGS map | Thermal camera + IMU |
| [**Twist-n-Sync**](./time_sync.md) | Sensors 2020 | Clock offset between rigidly attached devices | A gyroscope on each |
| [**Kalibr**](./time_sync.md), [**iKalibr**](./time_sync.md) | IROS 2013, arXiv 2024 | Time offset + extrinsics together | Target (Kalibr) or none (iKalibr) |
| [**Unsynchronized 4DGS**](./time_sync.md) (Sync-NeRF, Xu et al., SyncTrack4D) | 2024–2026 | Per-camera offsets from moving content | Several cameras seeing the same motion |

---

## Key Takeaways

1. **Check the timestamps before modelling anything.** In our recording, half of the extracted GoPro frames carried a timestamp 16.7 ms too late. Correcting them cut the GoPro reprojection error from 1.09 to 0.65 px ([measurements](./oic_5f_ais.md)). No blur or vibration method would have found that.
2. **Put shake in the poses, not in the pixels.** Stabilizing the video warps each frame differently and breaks the fixed camera model that bundle adjustment and 3DGS rely on. Model the motion with a continuous-time trajectory instead.
3. **"Vibration" is usually three separate problems:** pose noise between frames, rolling shutter within a frame, and blur within an exposure. Measure each one in pixels before choosing a method.
4. **Fix exposure at capture time.** A short exposure removes blur that software can only partly undo.
5. **Static and moving scenes need different sync.** With rigidly mounted sensors, use the gyro or bundle adjustment. For separate cameras watching a moving person, use the person's motion.

## Where This Feeds In

- [Scene 02](../02_deep_ba_and_geometric_grounding/README.md): GGPT, DMap and DeepBA take one pose per image, so they assume a global shutter and correct timing.
- [Scene 03](../03_feedforward_and_streaming_4dgs/README.md) and the [human track](../../human_recon/README.md): multi-camera 4DGS assumes synchronized views.
