# TPT-Bench

Target person tracking from a robot's point of view: a sensor cart is pushed behind one person through crowds. 48 sequences, 5.3 h, indoors and outdoors.

[Paper](https://arxiv.org/abs/2505.07446) | [Site](https://medlartea.github.io/tpt-bench/) | [Tools](https://github.com/MedlarTea/TPT-BENCH-TOOLS) | [Zenodo](https://doi.org/10.5281/zenodo.17718188)

**License:** CC BY 4.0. The footage shows real people in public places, so take care before publishing frames.

## Contents

- **Sensors:** panoramic camera, RGB-D (ZED), 3D LiDAR, IMU, odometry
- **Labels:** 2D boxes of the target person on the panoramic images, about 572,000 frames. No boxes for other people, no 3D boxes, no body pose

## Where to get it

| Source | Contents | Checked 2026-12-28 |
| :--- | :--- | :--- |
| Zenodo, 21.8 GB | Labels, descriptions, preview videos and baseline results for all 48 sequences. Rosbag and panoramic images for sequence 0015 only | Works without login |
| OneDrive, about 1 TB | All rosbags and panoramic images. Links and passwords are in the tools README | Returned 403 to a script; not tried in a browser |
| Baidu | Mirror | Not tested |

## Local copy

`data/tpt_bench/`: the Zenodo files without `evaluation_results.zip` (1.1 GB, baseline tracker outputs). The original archives are in `data/tpt_bench/_zips/`.

## Known problems

- `0002.bag` has no LiDAR or ZED recordings.
- `0019.zip` to `0026.zip` of the panoramic images were misnamed until 2026-01-26. Older copies must be downloaded again.

## Use here

Fits tests of keeping or finding the owner again in a crowd ([gs_follow_bench](../../../experiments/static_scene/studies/gs_follow_bench/PLAN.md)). Weak fit for avatars, because there are no body pose or 3D person labels.
