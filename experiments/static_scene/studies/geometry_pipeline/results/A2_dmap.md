# A2: DMap cameras

**Verdict: not adopted.** Matches COLMAP's cameras to 0.2 cm, and the trained 3DGS has about the same geometry. Neither main number improves by more than twice the seed spread, and head-height PSNR drops by 0.33 dB. COLMAP (A1) stays.

**Change against A1:** cameras from DMap: VGGT-Omega, dense matching, dense bundle adjustment. Command: `trial_omega.py ROOM 48` (chooses the photos), `trial_dmap.py ROOM 48`, `score_trial.py ROOM 48`.

## Training result

RaDe-GS, 30,000 steps, seeds 0 to 2. Cameras from DMap on all training photos, starting points from COLMAP. Commands: `make_scene.py ROOM A2 --cams dmap --points colmap`, `train.sh A2 "0 1 2" "office_view2 office1b apartment kitchen"`, `compare.py E1 A2`.

| Change against A1 | Mean | Twice the seed spread | Rule | office_view2 | office1b | apartment | kitchen |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Robot-height pixels more than 5 cm off (**main**) | -0.28 points (95% interval -0.58 to 0.00) | 0.70 | same | +0.26 | -1.48 | +0.10 | -0.02 |
| Free-floor agreement (**main**) | +0.63 points | 0.82 | same | +0.04 | +1.34 | +1.13 | -0.01 |
| PSNR, robot height (guard) | +0.01 dB | 0.05 | same | -0.09 | +0.09 | +0.01 | +0.04 |
| PSNR, head height (guard) | **-0.33 dB** | 0.04 | **worse** | -0.15 | -0.11 | -0.51 | -0.54 |

- **Use as a fallback:** where COLMAP fails or is too slow, DMap gives about the same geometry here, with 2.4 to 3 minutes per room for the cameras.
- The test photos are placed with COLMAP's cameras, which may explain part of the PSNR loss. This was not tested.

Full table: [raw/A2_vs_E1.txt](raw/A2_vs_E1.txt).

## Trial result

| Room | Photos placed | Position error, median / 90% | Rotation error, median / 90% |
| :--- | :--- | :--- | :--- |
| office1b | 44 of 48 | 0.2 / 0.6 cm | 0.04 / 0.26° |
| office_view2 | 46 of 48 | 0.2 / 0.5 cm | 0.06 / 0.19° |
| apartment | 48 of 48 | 0.3 / 1.4 cm | 0.07 / 0.24° |
| kitchen | 48 of 48 | 0.2 / 0.8 cm | 0.05 / 0.13° |
| office1b, 150 photos | 143 of 150 | 0.1 / 0.8 cm | 0.05 / 0.37° |

**All training photos** (`run_dmap.py`, `check_cameras.py`):

| Room | Photos placed | Position error, median / 90% | Off by more than 5 cm |
| :--- | :--- | :--- | :--- |
| office_view2 | 471 of 474 | 0.15 / 0.29 cm | 0 |
| office1b | 483 of 501 | 0.14 / 0.41 cm | 4 |
| apartment | 831 of 834 | 0.15 / 0.32 cm | 0 |
| kitchen | 870 of 870 | 0.18 / 0.39 cm | 0 |

- Every camera spot kept at least one photo. A room took 2.4 to 3 minutes and up to 28 GB of GPU memory.
- With 48 photos it took 10 to 60 s per room and about 9 GB of GPU memory for 48 photos.

**Limits:** the reference is COLMAP's own solution, so a camera better than COLMAP would also count as an error. DMap got the lens parameters. Sharp photos only. Weights are for noncommercial use only.
