# A3: GGPT's matching and bundle adjustment

**Verdict: rejected.** As accurate as DMap in three rooms, but it fails in office1b, and it cannot take a whole room of photos.

**Change against A1:** cameras from VGGT-1B, RoMa v2 matching and sparse bundle adjustment. Command: `trial_ggpt.py ROOM 48` (env `ggpt`), then `score_trial.py ROOM 48`. Same 48 photos and lens parameters as DMap.

| Room | Photos placed | Position error, median / 90% | Rotation error, median / 90% | DMap, median position |
| :--- | :--- | :--- | :--- | :--- |
| office1b | 48 of 48 | **35.3 / 484 cm** | 5.75 / 107° | 0.2 cm |
| office_view2 | 48 of 48 | 0.2 / 0.8 cm | 0.07 / 0.15° | 0.2 cm |
| apartment | 48 of 48 | 0.2 / 1.3 cm | 0.08 / 0.25° | 0.3 cm |
| kitchen | 48 of 48 | 0.5 / 1.4 cm | 0.08 / 0.23° | 0.2 cm |

- **Why office1b fails:** not examined. The room has large plain walls. GGPT places every photo, while DMap left out four there.
- **Scale:** it matches every photo with every other one, and keeps all matches in GPU memory. 48 photos took about 3 minutes and 17.7 GB. A room has 474 to 870 photos, which means about 100 to 330 times as many pairs.

**Limits:** one run. Photos were turned by 90 degrees, because GGPT works on landscape images. Times were measured on a shared GPU. VGGT-1B is for noncommercial use only.
