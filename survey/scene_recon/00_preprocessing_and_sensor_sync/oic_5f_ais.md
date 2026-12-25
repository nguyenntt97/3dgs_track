# Our Data: `oic_5f_ais` (Quest 3 + Head-Mounted GoPro)

- **Topic:** Scene 00 — Capture Preprocessing & Sensor Synchronization
- **Link back:** [Topic README](./README.md) | [Time sync](./time_sync.md) | [Shutter, blur, vibration](./shutter_blur_vibration.md) | [Multimodal capture](./multimodal_capture.md)
- **Data:** `data/input/oic_5f_ais`, seq1, 188 s. Measured 2026-12-23.

## What the Recording Contains

| Stream | Rate | Clock | Used today |
| :--- | :--- | :--- | :---: |
| Quest left / right RGB, 1728×1728 | 9.0 Hz | Quest | Yes |
| Quest left / right depth, 320×320 | 6.1 Hz | Quest | Yes |
| Headset pose | 50 Hz average, uneven (10–31 ms apart) | Quest | Yes |
| Controller poses | 50 Hz | Quest | No |
| GoPro HERO5 video, 2704×1520 | File says 59.94 fps, **really 29.97** | GoPro | Yes, 1,701 frames |
| **GoPro gyroscope** | **400 Hz** | GoPro | **No** |
| **GoPro accelerometer** | **200 Hz** | GoPro | **No** |
| **GoPro exposure and ISO** | Per real frame | GoPro | **No** |
| GoPro GPS | No fix (indoors) | GoPro | – |
| Audio chirps, start and end | 2 events | Both | Yes |

The gyro, accelerometer and exposure sit in the MP4's `gpmd` metadata track.

## Findings

### 1. Every second GoPro frame is a repeat, stamped 16.7 ms late

- All 5,968 odd-numbered frames repeat the frame before them. The likely cause is the camera's Auto Low Light mode, since the exposure is fixed at 33.3 ms and cannot fit in a 60 fps frame.
- 838 of the 1,701 extracted frames (49%) are such repeats, so their timestamps are one frame too late.
- **Test:** same bundle adjustment on 30,000 points, with and without the correction.

| | As now | Repeats corrected |
| :--- | :---: | :---: |
| GoPro reprojection error, median | 1.09 px | **0.65 px** |
| GoPro reprojection error, 90th percentile | 2.49 px | **1.83 px** |
| Quest left / right, median | 0.60 / 0.60 px | 0.60 / 0.60 px |
| GoPro time offset | +116.7 ms | +124.7 ms |

The smaller run reproduces the full run's numbers (1.09 px, +116.6 ms). 

**Effect on 3DGS** (RaDe-GS, three seeds, moments held out in all cameras; [full results](../../../outputs/preprocessing_benchmark/summary.md)):

- Held-out GoPro images improve from 24.4 to 25.1 dB PSNR. After fitting only the pose the gain is 0.14 dB, so most of it is better poses.
- Evenly spaced Quest images do not change (27.9 and 28.0 dB).
- Training on the Quest cameras **alone** gives better evenly spaced Quest images: 0.4–0.8 dB at equal visits per image (one seed). The cause is not known. Dropping blurred GoPro frames (limit 5 px) helped no more than dropping the same number at random.

### 2. The gyro confirms the size of the offset

- Correlating GoPro gyro with headset rotation, using no images, gives **+109.6 ms**, steady within 108.6–110.1 ms across eight parts of the recording.
- That is 15 ms below the corrected bundle-adjustment value. Half the exposure is 16.7 ms, so the gap fits video timestamps that mark the *start* of the exposure. This is not proven.
- The chirp alone is therefore about 110–125 ms off. Sound output delay on the headset is a plausible cause.

### 3. Blur is large; micro-vibration is small

Pixels are at the 1352×760 training size ($f$ = 563 px). Rotation speed is 16°/s median and 41°/s at the 90th percentile.

| Effect | Median | 90th percentile |
| :--- | :---: | :---: |
| **Motion blur**, 33.3 ms exposure | **5.3 px** | **13.5 px** |
| Late timestamp on repeats, 16.7 ms | 2.7 px | 6.8 px |
| Rolling shutter top to bottom, 13.3 ms | 2.1 px | 5.4 px |
| Blur if exposure were 2 ms | 0.3 px | 0.8 px |

| Rotational shake (RMS) | GoPro gyro | Not seen by headset tracking |
| :--- | :---: | :---: |
| 0.5–2 Hz | 22.9 px | 0.6 px |
| 2–8 Hz | 3.1 px | 0.3 px |
| 8–20 Hz | 0.3 px | 0.1 px |
| 25–60 Hz | 0.02 px | Above what headset poses can show |

- The headset already tracks most of the shake. What it misses includes mount flex and noise in both sensors.
- True vibration, above 25 Hz, is far below matching noise. **A vibration filter would not help this recording.**
- Only rotation was measured. Translation shake and the Quest cameras' own blur were not.

### 4. Depth maps are stamped about 53 ms late

- Each depth map stores its own headset pose. That pose matches the headset trajectory best **53 ms before** the map's timestamp (48–58 ms across the recording). Without the shift, the depth-to-headset rotation wobbles by 1.4° RMS; with it, 0.2°.
- So depth has to use its **recorded pose**, never a pose looked up by its timestamp. The existing dataset already does this.
- By timestamp, the nearest depth map looks 55 ms from an RGB frame. After the shift the median gap is about 12 ms.

### 5. Quest rolling shutter is not modelled

[ba_sync.py](../../../src/ba_sync.py) solves a readout time for the GoPro only. Ego-1K states the Quest 3 RGB cameras are rolling shutter too.

## Recommended Order

| Step | Action | Status |
| :--- | :--- | :--- |
| 1 | Detect repeated frames; map each to its real capture time or keep only the first copy | Done: [audit.py](../../../src/preprocess/audit.py), then `--frame-times` in [ba_sync.py](../../../src/ba_sync.py) |
| 2 | Coarse sync from chirps, including drift | Done |
| 3 | Fine offset from gyro against headset rotation, as a starting value and independent check | Done: [sync_gyro.py](../../../src/preprocess/sync_gyro.py). Rescues the solve when the chirp is wrong by 400 or 1500 ms |
| 4 | Bundle adjustment for offset, drift, readout and extrinsics | Done in [ba_sync.py](../../../src/ba_sync.py); add readout for the Quest cameras |
| 5 | Drop blurred frames | Done in [filter_blur.py](../../../src/filter_blur.py); could use gyro speed × exposure instead of image sharpness |
| 6 | Model remaining blur and rolling shutter in 3DGS, as in Gaussian Splatting on the Move | Missing, after 1–5 |
| 7 | Add gyro to the trajectory | Low priority here: about 0.6 px to gain |

## For the Next Recording

- **Lock the GoPro shutter** at 1/240 s or faster, let ISO rise, and add light. At 1/240 s, median blur falls from 5.3 to about 0.7 px.
- **Turn off Auto Low Light and stabilization.** Then check that consecutive frames differ.
- **Start and end with a few quick head turns** on all three axes, which gives the gyro sync a strong signal.
- **Move slowly in the parts that matter.** Every error above grows with rotation speed.
