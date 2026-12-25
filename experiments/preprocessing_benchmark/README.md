# Preprocessing benchmark: `oic_5f_ais` seq1

Does better sync and frame handling give better poses, and does that show up in 3DGS? The design and the rules for keeping a step
are in [the plan](../plan/preprocessing_benchmark.md). Results are in `outputs/preprocessing_benchmark/`.

| Variant | Change |
| :--- | :--- |
| Q | Quest cameras only |
| V0 | Current pipeline |
| V1 | V0 + repeated GoPro frames get the time of the frame they copy |
| V2 | V1 + gyro offset as the solver's starting value (Levels A and B only) |
| V3 | V1 + sharpest real GoPro frame near each Quest frame (`select_frames.py`, `make_select_dataset.py`) |
| V5a, V5b | V3 without GoPro images above 10 px, 5 px of blur |
| R5 | Control for V5b: as many GoPro images dropped, at random |

| Level | Question | Script |
| :--- | :--- | :--- |
| A | Can the tools recover a known error? | `test_audit_sync.py` (audit, gyro), `inject.py` (solver), `start_value.py` (V2, repeatability) |
| B | Are the poses right on images the solver never saw? | `run_ba.sh`, `score_geometry.py` |
| C | Are the rendered images and depth better? | `run_nvs.sh`, `score_nvs.py`, `summarize.py` |
| C, control | Is Quest-only better just because it sees each image more often? | `run_controls.sh`, `compare_controls.py` |

## Run

```bash
bash experiments/preprocessing_benchmark/run_all.sh
```

The audit and gyro sync take a few minutes on the CPU. Each full bundle adjustment needs about 13 GB of GPU memory, and each
3DGS model takes 11 minutes plus 4 for scoring (25 plus 4 when the GPU is shared). Finished models and scores are skipped on a rerun.

## Rules that keep the comparison fair

- `split_oic_5f_ais_seq1.json` is made once and shared by all variants. When a moment is held out, all three cameras are held out:
  193 moments spread evenly (the least blurred of every 8) and 109 in 2-second blocks (harder).
- Held-out images are used in neither the bundle adjustment nor the 3DGS training. The feature matching did see them, but only as
  test measurements.
- Each variant refines its own GoPro lens, so GoPro renders are warped back to one common image before scoring.
- Level C reports each score twice: at the predicted pose, and after fitting only that pose to the image.

## Environments

`radegs` (bundle adjustment, 3DGS, image scores) and `dn-splatter` (tables and Quest depth export; it has pandas).
