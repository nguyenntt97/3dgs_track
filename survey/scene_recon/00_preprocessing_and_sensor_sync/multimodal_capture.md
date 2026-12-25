# Multimodal Capture: Headset Poses + RGB + Depth + IMU

- **Topic:** Scene 00 — Capture Preprocessing & Sensor Synchronization
- **Link back:** [Topic README](./README.md) | [Our data](./oic_5f_ais.md)

## One-Line Summary
Sensors at different rates should meet on one continuous trajectory, each queried at its own time, instead of being paired to the nearest frame.

## Closest Match: Photoreal Scene Reconstruction from an Egocentric Device

[arXiv 2506.04444](https://arxiv.org/abs/2506.04444), Meta Reality Labs, SIGGRAPH 2025. [Project page with code and data](https://www.projectaria.com/photoreal-reconstruction/).

1. **Trajectory:** visual-inertial odometry gives a high-rate path (1 kHz on Project Aria).
2. **Visual-inertial bundle adjustment (VIBA):** treats the RGB camera as rolling shutter, and refines calibration over time. Camera time offsets are solved too when the hardware gives no exact trigger time.
3. **Image formation in 3DGS:** samples the pose along the readout, and models exposure and gain.
4. **Capture rule:** RGB exposure capped at **2 ms**. Noise is averaged out across views, while blur is hard to undo.

**Their Quest 3 recording** (one sequence, Table 3):

| Version | PSNR | SSIM | LPIPS |
| :--- | :---: | :---: | :---: |
| Full method | **29.54** | **0.9147** | **0.2271** |
| Without VIBA | 27.27 | 0.8737 | 0.2731 |
| Without motion sampling | 28.85 | 0.9012 | 0.2344 |

Calibration and trajectory gave more than the rendering model did, so that is the part to copy first. The trajectory step relies on Project Aria's own service, so [ba_sync.py](../../../src/ba_sync.py) has to play that role for us.

## Related

| Work | What it adds | Limits for us |
| :--- | :--- | :--- |
| [**Ego-1K**](https://arxiv.org/abs/2603.13741) (CVPR 2026) | Quest 3 + 12 extra head-mounted cameras. States that the Quest 3 RGB cameras are **rolling shutter**. Finds camera orientation can shift 0.1–0.2°, so it recalibrates online. Stereo depth helps initialize splats | Hardware-synchronized, so it avoids our main problem |
| [**iKalibr**](https://arxiv.org/abs/2407.11420) (2024) | Target-free calibration of IMU, camera, LiDAR and radar, including time | No headset depth |
| [**3DGS-Calib**](https://arxiv.org/abs/2403.11577) (2024) | Calibrates LiDAR and camera in space and time through 3DGS | Driving scenes, no IMU |
| [**Meta Depth API**](https://developers.meta.com/vr/documentation/unity/unity-depthapi-overview/) | Source of the Quest depth maps. Minimum useful range about 0.2 m | We found no published accuracy or latency figures |

## Fusion Rules

1. **One continuous trajectory** in the headset frame; every sensor is a fixed extrinsic plus a time offset.
2. **Query at the sensor's own time.** Do not give a depth map the pose of the nearest RGB frame.
3. **Depth is a soft constraint.** Use it for scale, for initialization and as a robust loss, with less weight at edges and long range.
4. **Mask what moves** with the wearer (hands, controllers) and other people.
5. **Match color and exposure** between cameras, for example with a per-image exposure term, before blaming geometry.
6. **Keep an independent check.** Hold one signal out of the optimization, such as image flow or the gyro.

## Open Gap

We did not find a paper that fuses *asynchronous* headset RGB, headset depth and a second camera with its own IMU into 3DGS. This was a handful of searches, not a full review.

*Reading depth: the egocentric paper and Ego-1K from parts of the full text. The others from abstracts and documentation summaries.*
