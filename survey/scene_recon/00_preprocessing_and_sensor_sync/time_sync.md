# Time Synchronization Across Devices

- **Topic:** Scene 00 — Capture Preprocessing & Sensor Synchronization
- **Link back:** [Topic README](./README.md) | [Our data](./oic_5f_ais.md)

## One-Line Summary
Find the offset (and slow drift) between clocks, using a shared event, shared motion, or the reconstruction itself.

## What Has to Be Estimated

For a frame stamped $t$ by one device, its time on the reference clock is

$$\tau(t, v) = t + d + r\,(t - t_0) + \rho\,(v - c_y)/H + e/2$$

- $d$: constant offset. $r$: clock drift (parts per million).
- $\rho$: rolling-shutter readout time, so image row $v$ has its own time.
- $e/2$: half the exposure, if the timestamp marks the *start* of the exposure.

An error $\delta$ in $\tau$ costs about $f\,\omega\,\delta$ pixels at rotation speed $\omega$, so sync only matters as much as the camera or the subject moves.

## Methods

| Family | Works | How | Accuracy reported | Fits our data? |
| :--- | :--- | :--- | :--- | :--- |
| **Shared event** | Audio chirp, slate, flash | Find the same event in both streams | Limited by playback and trigger delay | Have it: chirps at start and end. Good for drift, biased offset |
| **Shared rotation** | [Twist-n-Sync](https://www.mdpi.com/1424-8220/21/1/68) (Sensors 2020), [SmartDepthSync](https://arxiv.org/abs/2111.03552) (2021) | Correlate gyroscope signals of rigidly attached devices | Microseconds (clocks); sub-millisecond (RGB + depth frames) | **Yes.** GoPro gyro against headset rotation, no images needed |
| **Joint calibration** | [Kalibr](https://github.com/ethz-asl/kalibr) (IROS 2013), [iKalibr](https://arxiv.org/abs/2407.11420) (2024) | Continuous-time spline; solve offset and extrinsics together. Kalibr uses a target, iKalibr does not | Fraction of a sample period; iKalibr within about 0.8 ms of Kalibr | Yes, as an independent check of the extrinsic |
| **Online, in odometry / BA** | [Qin & Shen](https://arxiv.org/abs/1808.00692) (IROS 2018) | Offset is one more state variable | – | **In use:** [ba_sync.py](../../../src/ba_sync.py) solves $d$, $r$ and $\rho$ |
| **Rendering-based** | [3DGS-Calib](https://arxiv.org/abs/2403.11577) (2024) | Optimize offset and pose through a 3DGS render | – | Possible, LiDAR + camera only so far |
| **Shared scene motion** | See below | Match a moving subject across cameras | Sub-frame | Not for a static room. Yes for multi-camera people capture |

## Unsynchronized Cameras Watching a Moving Subject

| Work | Coarse step | Fine step | Note |
| :--- | :--- | :--- | :--- |
| [**Sync-NeRF**](https://arxiv.org/abs/2310.13356) (AAAI 2024) | – | Learn one time offset per video with a dynamic NeRF | Handles small offsets; SyncTrack4D reports it struggles with large ones |
| [**Xu et al.**](https://arxiv.org/abs/2511.11175) (AAAI 2026) | LoFTR matches on the segmented subject; pick the offset with most RANSAC inliers | Learn a per-camera offset through the deformation network | Plug-in for deformation-based 4DGS. Assumes a pure shift, no drift |
| [**SyncTrack4D**](https://arxiv.org/abs/2512.04315) (Dec 2025) | Match dense 4D tracks across videos, then global alignment | Motion-spline 4DGS | Below 0.26 frames on average. Needs known cameras |

These matter for the project's human target, where several independent cameras film a person. MVHumanNet-style studio data is already synchronized.

## Pitfalls

- **Container frame rate is not capture rate.** Cameras can repeat frames to fill the file's nominal rate. Difference consecutive frames before trusting `index / fps`.
- **A shared event is only as good as its logged time.** Sound logged when playback is *requested* comes out later.
- **Offset trades off with other parameters.** During steady rotation a time offset looks like an extrinsic rotation. Varied motion separates them.
- **Drift needs two events,** one at each end.
- **A tiny formal error is not accuracy.** Our bundle adjustment reported ±0.01 ms while the frame times had a 16.7 ms error in half the images.

*Reading depth: Xu et al. and SyncTrack4D from the full text. The others from abstracts and search summaries.*
