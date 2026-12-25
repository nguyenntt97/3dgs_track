# Rolling Shutter, Motion Blur and Micro-Vibration

- **Topic:** Scene 00 — Capture Preprocessing & Sensor Synchronization
- **Link back:** [Topic README](./README.md) | [Our data](./oic_5f_ais.md)

## One-Line Summary
A frame is not taken from one pose. Model the camera path through the readout and the exposure, and decide by measurement which part of the shake is worth modelling.

## Three Effects Often Called "Vibration"

| Effect | Time scale | Looks like | Fix |
| :--- | :--- | :--- | :--- |
| **Pose jitter** | Between frames | Sharp frames that do not line up; doubled edges in 3DGS | Continuous-time trajectory, IMU prior, pose refinement |
| **Rolling shutter** | Within the readout (5–30 ms) | Skew when turning, "jello" when vibrating | One pose per row |
| **Motion blur** | Within the exposure | Soft frames | Shorter exposure; otherwise render the blur |

Pixel size of each: $f\,\omega\,\Delta t$, with $\Delta t$ the readout or exposure time.

## Methods

| Work | Trajectory model | Blur | Rolling shutter | IMU | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [**Gaussian Splatting on the Move**](https://arxiv.org/abs/2403.13327) (ECCV 2024) | Constant linear + angular velocity per frame, refined in training | Yes | Yes | For the starting velocity | Moves Gaussian centres in screen space, so no extra network. Code available. Slower to train (81 vs 19 min on one iPhone scene) |
| [**BAD-Gaussians**](https://arxiv.org/abs/2403.11831) (2024) | Camera path within each exposure, optimized with the Gaussians | Yes | – | – | Code available |
| [**Casual3DHDR**](https://arxiv.org/abs/2504.17728) (ACM MM 2025) | One cumulative SE(3) B-spline for the whole video | Yes | – | – | Also solves exposure time and camera response, so it suits auto-exposure video |
| [**TRGS-SLAM**](https://arxiv.org/abs/2603.20443) (2026) | Separate position and rotation B-splines | Yes | Yes | **Fused directly** with the 3DGS map | Built for thermal cameras; the spline + IMU loss is the reusable part |
| [**Egocentric photoreal reconstruction**](https://arxiv.org/abs/2506.04444) (SIGGRAPH 2025) | 1 kHz visual-inertial trajectory, sampled per row | By short exposure | Yes | Yes | See [multimodal capture](./multimodal_capture.md) |

## Why Not Stabilize the Video First?

- Stabilizers warp or crop each frame differently, so there is no longer one set of intrinsics. Bundle adjustment and 3DGS both assume one.
- [GaVS](https://arxiv.org/abs/2506.23957) (SIGGRAPH 2025) runs the other way: it *uses* camera poses and a local 3D reconstruction to produce a stable video. It is a viewing tool, not preprocessing.
- For the same reason, turn off in-camera stabilization when recording.

## Which Shake Can Be Recovered?

- A pose stream sampled at $F$ Hz cannot represent motion above $F/2$. An IMU at 200–1000 Hz can.
- Knot spacing sets the limit in bundle adjustment. Knots every 0.5 s follow slow tracking drift, not vibration.
- Translation shake of size $x$ moves a point at depth $Z$ by $f x / Z$ pixels, so it matters mostly for near objects. For example, 1 mm at 2 m is 0.3 px at $f$ = 563 px.

## Decision Rule

1. Take the gyro's power spectrum and convert each band to pixels.
2. **Below about 0.3 px:** ignore it. Matching noise is larger.
3. **0.3–2 px, and the pose stream misses it:** add the gyro to the trajectory.
4. **Blur above about 2 px:** drop those frames if coverage allows, otherwise render the blur.
5. **Large at one frequency:** fix the mount.

The pixel limits are our rule of thumb, not from a paper.

*Reading depth: Gaussian Splatting on the Move, Casual3DHDR and TRGS-SLAM from parts of the full text. BAD-Gaussians and GaVS from abstracts.*
