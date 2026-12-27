# A4: VGGT-Omega cameras

**Verdict: rejected.** Not accurate enough to replace COLMAP. Trial, one run, 48 photos per room.

**Change against A1:** cameras and lenses come from one pass of VGGT-Omega (`vggt_omega_1b_512.pt`), without any refinement. Command: `trial_omega.py ROOM 48`, then `score_trial.py ROOM 48`.

| Room | Position error, median / 90% | Rotation error, median / 90% | Own points within 5 cm of the mesh |
| :--- | :--- | :--- | :--- |
| office1b | 19.8 / 38.4 cm | 3.07 / 9.46° | 4.2% |
| office_view2 | 15.1 / 37.9 cm | 2.76 / 6.46° | 8.1% |
| apartment | 14.2 / 27.3 cm | 2.12 / 4.65° | 21.2% |
| kitchen | 18.6 / 36.0 cm | 2.43 / 5.29° | 12.3% |

- 150 photos in office1b did not help: 24.3 cm.
- Fast: 3 s for 48 photos, 12 s for 150 (16.9 GB).
- Its depth is still useful with accurate cameras: see B4.

**Limits:** the reference is COLMAP's own solution. The network was not given the lens parameters. Weights are for noncommercial use only.
