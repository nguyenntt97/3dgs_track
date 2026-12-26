# Plan: Preprocessing Pipeline and Benchmark for Quest + GoPro

Status (2026-12-24): **steps 1–4 of the work order are done** ([results](../../../../outputs/preprocessing_benchmark/summary.md)); the blur test (V3 and V5) is done, and neither step is adopted. V4 was not run. Written 2026-12-23. Background: [Scene 00 survey](../../../../survey/scene_recon/00_preprocessing_and_sensor_sync/README.md), [data findings](../../../../survey/scene_recon/00_preprocessing_and_sensor_sync/oic_5f_ais.md).

## Goal

Turn a raw Quest + GoPro recording into a 3DGS dataset with correct times and poses, and prove which steps help. A step stays only if the benchmark shows a gain.

**Not in scope:** human tracking, simulation-ready meshes, changes to the capture app.

## 1. Pipeline

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
flowchart TD
    Q["<b>Quest 3</b><br/>left and right images, depth,<br/>headset pose, chirps"]
    G["<b>GoPro</b><br/>video, gyro, exposure, chirps"]

    A["<b>1. Audit</b><br/>find repeated GoPro frames,<br/>recover their real capture time"]
    S["<b>2. Sync</b><br/>chirps: offset and drift<br/>gyro: check and safe start value"]
    F["<b>3. Frame selection</b><br/>sharpest GoPro frame<br/>near each Quest frame"]
    D["<b>4. Dataset build</b><br/>undistort, rough poses"]
    B["<b>5. Matching and bundle adjustment</b><br/>poses, time offset, drift,<br/>rolling shutter, GoPro lens"]
    L["<b>6. Blur filter</b><br/>drop GoPro frames above<br/>5 or 10 px of blur"]
    T["<b>7. Export and 3DGS training</b><br/>RaDe-GS, 30,000 steps"]

    H["<b>Held-out moments</b><br/>302 moments, hidden from<br/>solver and training"]
    LA["<b>Level A</b><br/>recover a known,<br/>injected error"]
    LB["<b>Level B</b><br/>pose error on<br/>held-out images"]
    LC["<b>Level C</b><br/>rendered image and<br/>depth quality"]

    Q --> A
    G --> A
    A --> S --> F --> D --> B --> L --> T
    A -.-> LA
    S -.-> LA
    B -.-> LA
    B -.-> LB
    T -.-> LC
    H -.-> LB
    H -.-> LC

    classDef input fill:#e8eaed,stroke:#5f6368,color:#111111
    classDef done fill:#d3ecd9,stroke:#2e7d46,color:#111111
    classDef testing fill:#ffe7c2,stroke:#b26a00,color:#111111
    classDef score fill:#d6e4fb,stroke:#2f5fb3,color:#111111
    class Q,G input
    class A,S,D,B,T done
    class F,L testing
    class H,LA,LB,LC score
```

Green: built and tested. Orange: tested, no gain, not adopted. Blue: benchmark. Dotted arrows lead to scores.

Still separate scripts today: the single `run.py` command, the per-image metadata of stage 7 and the Quest readout of stage 5 are not built. The gyro start value was tested on its own and is not yet the default.

One command, `src/preprocess/run.py --config <yaml>`. Each stage writes a JSON report and stops the run if its check fails.

| # | Stage | What it does | Check | Code |
| :-- | :--- | :--- | :--- | :--- |
| 1 | **Audit** | Reads gyro, accelerometer and exposure from the MP4. Finds repeated frames. Reports rates and gaps for every stream | Repeats found and mapped; no missing stream | New |
| 2 | **Sync** | Chirps give offset and drift. Gyro against headset rotation refines the offset | Offset spread across 8 parts of the recording below 2 ms | Chirp exists; gyro new |
| 3 | **Frame selection** | Works on real frames only. Picks the least blurred GoPro frame near each Quest frame, using gyro speed × exposure | Coverage: no gap above 0.5 s | New |
| 4 | **Dataset build** | Undistorts, sets the initial pose at each frame's true time | Image count and times match stage 3 | Extend `quest_to_radegs.py` |
| 5 | **Matching + bundle adjustment** | Solves poses, offset, drift, readout, extrinsics and GoPro lens | Gyro and bundle-adjustment offsets agree within 20 ms (half-exposure gap expected) | Extend `ba_sync.py`: Quest readout, held-out frames |
| 6 | **Blur filter** | Drops frames above a blur limit in pixels, unless that opens a coverage gap | Coverage, as in stage 3 | Replace the sharpness rule in `filter_blur.py` |
| 7 | **Export** | RaDe-GS dataset, plus per-image time, exposure, readout and velocity | Loads and trains for 100 steps | New, small |

**Later, only if the results call for it:** blur and rolling-shutter-aware 3DGS training (variant V6), and gyro inside the trajectory. The gyro could recover only about 0.6 px.

### Design choices

- **Old behaviour stays available.** New behaviour sits behind flags, and existing datasets are never overwritten.
- **SIFT matching, not VGGT.** Both gave the same offset (116.6 and 116.4 ms) and the same image alignment (3.87 px), and VGGT took 76 minutes.
- **No video stabilization,** because it breaks the fixed camera model.

## 2. Benchmark

Three levels, from cheap and exact to slow and realistic.

### Level A: Known-answer tests (does sync work?)

The Quest right camera shares a clock with the left one, and bundle adjustment puts them within 0.7 ms. So we can treat the right camera as a foreign device, damage its timestamps by a known amount, and check what comes back.

| Injected error | Values | Metric |
| :--- | :--- | :--- |
| Constant offset | ±20, ±60, ±120 ms | Offset error (ms) |
| Clock drift | ±50 ppm | Drift error (ppm) |
| Repeated frames | Every second frame one frame-time late | Fraction detected |
| Pose noise | 0.1°, 0.5° | Offset error (ms) |

**Pass:** offset error at most 1 ms and drift error at most 5 ppm. Repeat detection is tested on synthetic repeats made from real GoPro frames and must be 100%.

### Level B: Held-out geometry (are poses right?)

Held-out frames take no part in bundle adjustment. Their pose is *predicted* from the trajectory, clock and extrinsics, so a timing mistake shows up directly.

| Metric | Why |
| :--- | :--- |
| **Held-out reprojection error**, median and 90th percentile, per camera (primary) | Matches in held-out frames against 3D points built from the other frames |
| Error split by rotation speed | Timing errors grow with speed; other errors do not |
| Offset repeatability, first half against second half | Formal error bars were far too optimistic before |
| Gyro offset against bundle-adjustment offset | Independent of images |

### Level C: Downstream 3DGS (does it matter?)

RaDe-GS, same settings for every variant, 30,000 iterations.

| Metric | Protocol |
| :--- | :--- |
| **PSNR, SSIM, LPIPS** per camera (primary: GoPro and Quest separately) | Predicted pose, no pose tuning |
| The same, after optimizing only the test pose | Separates "wrong pose" from "bad reconstruction" |
| Depth error against held-out Quest depth maps | Relative comparison only, since Quest depth accuracy is unknown |
| Training time, number of Gaussians | Cost |

### Rules taken from the survey

| Rule | Source |
| :--- | :--- |
| Hold out 1 in 8, and take the **least blurred** of each 8 | Gaussian Splatting on the Move |
| Report scores with and without test-pose optimization | Gaussian Splatting on the Move |
| Remove one component at a time | Egocentric paper, Gaussian Splatting on the Move |
| Keep one signal out of the optimization as a check | Scene 00 multimodal note |
| One scorer for every method | Our DMap vs GGPT experiment |

### Rules we add

- **Hold out whole moments.** When a moment is held out, left, right and GoPro are all held out. Otherwise the other eye leaks the answer.
- **Fixed test list, chosen once** from real video frame numbers before any variant runs. RaDe-GS's own split picks every 8th file, so it changes whenever frames are filtered.
- **Second, harder split:** a few 2-second blocks held out, because neighbours 0.1 s away make the main split easy.
- **Color correction:** the same per-image gain and offset fit for every variant, since exposure differs between cameras.
- **Noise floor:** three seeds per variant, and confidence intervals from resampling blocks of time.

## 3. Variants

| ID | Change from the previous row | Question |
| :--- | :--- | :--- |
| Q | Quest cameras only | Does the GoPro help at all? |
| V0 | Current pipeline | Baseline |
| V1 | + repeated frames fixed | Does the 1.09 → 0.65 px gain reach 3DGS? |
| V2 | + gyro offset as the starting value | Same result from a bad chirp? (Levels A and B only) |
| V3 | + least-blurred frame selection | Is less blur worth it? |
| V4 | + Quest rolling shutter | Does it matter for the Quest cameras? |
| V5 | + blur filter, limits of 5 and 10 px | Best trade between sharpness and coverage |
| V6 | + blur-aware training | **Optional second round** |

**Adoption rule:** keep a step if it improves its primary metric by more than twice the seed-to-seed spread, and makes no other camera worse by more than that spread.

**What to expect:**
- V1 should give the largest pose gain.
- V3 will be modest. Median blur drops from 5.4 to 4.4 px.
- V5 has little room. Only 9% of real GoPro frames have under 2 px of blur, so strict filtering would empty the scene.
- If V1–V5 leave GoPro images soft, V6 or a new recording is the real answer.

## 4. Work Order

| Step | Deliverable | Stop and report if |
| :--- | :--- | :--- |
| 1 | Audit + sync, with tests on synthetic repeats | Any check fails |
| 2 | Fixed test list; Level A and B scorers; V0 scored | V0 does not reproduce the known 1.09 px fit |
| 3 | V1 and V2 on Levels A and B | V1 does not beat V0 on held-out frames |
| 4 | Level C scorer; Q, V0 and V1 with three seeds | Seed spread is larger than the V0–V1 gap |
| 5 | V3, V4, V5 on all levels | – |
| 6 | Report, recommended default config, survey note updated | – |
| 7 | Decide on V6 | – |

### Files

```
src/preprocess/          run.py, gpmf.py, audit.py, sync_gyro.py, select_frames.py, export.py
src/ba_sync.py           + Quest readout, + held-out frames, + corrected times
src/quest_to_radegs.py   + corrected times, + selected frames
experiments/static_scene/studies/preprocessing_benchmark/
                         README.md, configs/, make_split.py, inject.py, score_geometry.py, score_nvs.py, run_all.sh
outputs/preprocessing_benchmark/    summary.md, per-image CSV, plots
data/preprocessing_benchmark/       datasets and models (data drive)
```

### Compute (RTX 5090)

| Item | Basis | Time |
| :--- | :--- | :--- |
| Level A, about 12 small bundle adjustments | 1.6 min each, measured | 20 min |
| Matching, 2 image sets | About 10 min each, estimated from file times | 20 min |
| Bundle adjustment, 5 full runs | 12.5 min each, measured | 1 h |
| 3DGS, 7 configurations × 3 seeds | 9 min each, measured | 3.2 h |
| **Total for V0–V5** | Scoring not included | **About 5 h** |

Disk: roughly 15–20 GB on the data drive, which has 288 GB free.

## 5. Risks

| Risk | Handling |
| :--- | :--- |
| **Only one recording exists.** Results may not carry over | Say so in the report. Best fix: 2–3 more recordings, at least one with a locked fast shutter |
| Held-out frames are blurred too, so image scores reward blur | Least-blurred test frames; geometry metric is primary for sync |
| Quest depth and mesh come from the uncorrected poses | Do not use the old mesh for scoring. Use raw depth maps |
| Old GoPro lens calibration was off by 11% in focal length | Every variant refines the lens in bundle adjustment |
| Gyro and video clocks inside the GoPro may differ slightly | Gyro is a starting value and a check, never the final answer |

## 6. Optional External Check

The [smartphone dataset](https://zenodo.org/records/10848124) from Gaussian Splatting on the Move has 11 recordings with IMU, exposure and readout times. It fits V6, where published scores exist. Its license has to be checked before downloading.
