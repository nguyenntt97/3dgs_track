# A2: DMap cameras

**Verdict: open, trial passed.** Matches COLMAP's cameras from 48 photos. Not yet used to train a 3DGS.

**Change against A1:** cameras from DMap: VGGT-Omega, dense matching, dense bundle adjustment. Command: `trial_omega.py ROOM 48` (chooses the photos), `trial_dmap.py ROOM 48`, `score_trial.py ROOM 48`.

| Room | Photos placed | Position error, median / 90% | Rotation error, median / 90% |
| :--- | :--- | :--- | :--- |
| office1b | 44 of 48 | 0.2 / 0.6 cm | 0.04 / 0.26° |
| office_view2 | 46 of 48 | 0.2 / 0.5 cm | 0.06 / 0.19° |
| apartment | 48 of 48 | 0.3 / 1.4 cm | 0.07 / 0.24° |
| kitchen | 48 of 48 | 0.2 / 0.8 cm | 0.05 / 0.13° |
| office1b, 150 photos | 143 of 150 | 0.1 / 0.8 cm | 0.05 / 0.37° |

- It took 10 to 60 s per room and about 9 GB of GPU memory for 48 photos.
- **Open question:** some photos were not placed. Find out which, and whether that leaves holes.

**Limits:** the reference is COLMAP's own solution, so a camera better than COLMAP would also count as an error. DMap got the lens parameters. Sharp photos only. Weights are for noncommercial use only.
