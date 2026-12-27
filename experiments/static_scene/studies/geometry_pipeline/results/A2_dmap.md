# A2: DMap cameras

**Verdict: open, trial passed.** Matches COLMAP's cameras to 0.2 cm, also with all photos of a room. Training with them is running.

**Change against A1:** cameras from DMap: VGGT-Omega, dense matching, dense bundle adjustment. Command: `trial_omega.py ROOM 48` (chooses the photos), `trial_dmap.py ROOM 48`, `score_trial.py ROOM 48`.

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
