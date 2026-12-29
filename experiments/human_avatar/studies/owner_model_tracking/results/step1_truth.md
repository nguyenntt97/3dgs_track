# Step 1: true distance, frame list and scorer

TPT-Bench 0015, 2026-12-29. **Done; the stop rule is not triggered.** The person has a trusted true distance in 1,759 of the 1,968 lidar scans where the
label says visible (89%). No tracker has been run.

## Run it

From this study's folder, in the `radegs` environment. About one minute in total.

```bash
D=../../../../data/owner_model_tracking/tpt_bench_0015
python extract_tpt_bench.py $D/0015.bag $D/frames 24
python tpt_truth.py && python tpt_frames.py && python score.py --self-test
```

## How the truth is made

The truth comes from the **lidar**, not from the stereo depth the plan first named, so depth stays free as a possible input. The label box on the
panorama selects lidar points. They are split into groups by range, and the person is the largest group at whose range the top of the box is at head
height. Scans that fail this, or jump away from their neighbors, are not used.

| Check | Result |
| :--- | :--- |
| Person's height from box and distance | Median 1.55 m, 90% of scans 1.31 to 1.65 m |
| Lidar points drawn on 24 color images | On the right person in the trusted scans looked at. At 163 s a neighbor's points are partly included |
| Stereo depth against lidar on the person | Median within 3 cm up to 2 m and 4 cm up to 3 m, then 9 to 13 cm too near |
| Frame-to-frame noise of the truth | 0.2 cm standing, 0.7 cm overall |

**Expect a constant error of about 2 cm** from the calibration. The stereo check is not fully independent, because stereo depth of the still scene was
used to correct that calibration.

## Corrections to the data

| Finding | Handling |
| :--- | :--- |
| The published lidar position is off by about 8 cm: nearby people were shifted sideways and the floor did not fit | Refitted on 48 still scans. Two halves agree to 0.3 cm, two places to 2.4 cm. The new height gap also fits separate floor measurements |
| Panorama labels are 114 ms off the color camera, lidar 11 ms | Measured from the cart's turning in every sensor, corrected |
| Odometry seemed to sink by 15 m | Its axes are tilted by 11.7° against gravity. Along gravity it changes by 2.3 m |
| Odometry over one second differs from lidar matching by 6.6 cm (median) and 27 cm (90th percentile), for 0.93 m of motion | **Open.** Part of it is error of the matching itself. G3 has to be tried with and without odometry |

The camera is 44 cm above the floor (median) and tilted up by **10°**, not the 30° the plan had.

## Frames that are scored

One frame per lidar scan. Ten-second blocks alternate between dev and test, and 120 to 130 s is kept for the person's own bone lengths.

| Range (m) | Dev | Test | Test: head cut off | Test: seen only up to the hips | Test: dark |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.5–1 | 45 | 16 | 16 | 16 | 16 |
| 1–1.5 | 71 | 184 | 174 | 0 | 184 |
| 1.5–2 | 85 | 92 | 9 | 0 | 85 |
| 2–3 | 43 | 29 | 0 | 0 | 10 |
| 3–5 | 218 | 254 | 0 | 0 | 83 |
| 5–9 | 112 | 126 | 0 | 0 | 66 |
| **All** | **574** | **701** | **199** | **16** | **444** |

- **Real legs-only views are rare:** 16 test frames. The legs-only test therefore hides everything above 1.0 m, at an image row stored per frame.
- **Close views are dark:** 279 of the 305 test frames at 1 to 3 m have a median gray value below 25 of 255 on the person, partly because of dark trousers.
- **One person, one place, one evening.** Dev and test show the same person. Results are a pilot.

## Scorer

[score.py](../score.py) measures distance to the **front of the body at hip height**, where the lidar sees it. A body model is read along the same
rays, so no thickness has to be guessed. Known faults were fed through it:

| Fault put in | Error (cm) | Bias (cm) | Acceleration error (m/s²) | Lag (ms) |
| :--- | ---: | ---: | ---: | ---: |
| None | 0.0 | 0.0 | 0.0 | 0 |
| 5 cm too far | 5.0 | 5.0 | 0.0 | 0 |
| 3 cm noise | 1.9 | -0.3 | 7.4 | -1 |
| 33 ms late | 0.6 | 0.0 | 1.8 | 33 |
| 100 ms late | 1.7 | -0.1 | 4.9 | 100 |
| Constant distance | 204 | 36 | 2.6 | – |

- **A frozen distance has a lower acceleration error than a tracker with 3 cm noise.** Steadiness only counts together with distance error and lag.
- **Lag is less certain for noisy results:** the spread is 4 ms at 3 cm noise and 16 ms at 10 cm.
