# C2: training guided by DMap's depth

**Verdict: fails the image guard under the current rule, decision open.** Both main numbers improve far beyond the seed spread, the largest gain so far. But head-height PSNR drops by 0.11 dB, and the limit is 0.05 dB. Whether the guard is too strict is a question for the user.

**Change against C1:** an extra loss that pulls the rendered depth of the training photos toward DMap's depth: L1 on inverse depth, weight falling from 1 to 0.01 over the run. Pixels next to depth jumps are left out. No low or held-out photo is used. Cameras and starting points are COLMAP's (A1, B1). RaDe-GS, 30,000 steps, seeds 0 to 2. Commands: `GUIDE=depth SCENE=B1 TRAINER=<study>/train_guided.py bash train.sh C2 "0 1 2" "office_view2 office1b apartment kitchen"`, `compare.py E1 C2`.

| Change against C1 | Mean | Twice the seed spread | Rule | office_view2 | office1b | apartment | kitchen |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Robot-height pixels more than 5 cm off (**main**) | **-3.17 points** (95% interval -4.17 to -2.20) | 0.66 | **better** | +0.43 | -10.79 | -1.62 | -0.72 |
| Free-floor agreement (**main**) | **+3.22 points** | 0.70 | **better** | +0.03 | +10.10 | +2.58 | +0.19 |
| Free floor wrongly blocked | -3.37 points | 0.70 | better | -0.05 | -10.37 | -2.91 | -0.15 |
| Test routes found | +10.8 points | 2.3 | better | +0.5 | +28.0 | +14.3 | +0.2 |
| Real obstacles missed next to free floor | **+1.50 points** | 0.92 | **worse** | +0.24 | +2.90 | +3.54 | -0.66 |
| PSNR, robot height (guard) | -0.03 dB | 0.07 | same, worse in office_view2 | -0.32 | +0.19 | -0.03 | +0.06 |
| PSNR, head height (guard) | **-0.11 dB** | 0.05 | **worse** | -0.02 | -0.31 | -0.11 | 0.00 |
| LPIPS (guard), robot / head height | -0.001 / -0.002 | 0.001 / 0.001 | better / better | | | | |

Full table: [raw/C2_vs_E1.txt](raw/C2_vs_E1.txt).

- **Where it helps:** office1b and apartment, where stray Gaussians block the floor. office_view2 and kitchen barely change.
- **Risk:** it misses more real obstacles. On the apartment map of seed 0 most are thin strips along walls, and a few are gaps in the edge of the room. No test route passed through a real obstacle.

**Limits**

- The free-floor metric was changed after the first C2 run (office1b, seed 0), see [PLAN.md](../PLAN.md). With the first version C2 still gains 1.71 points, but gets worse in office_view2 (-0.55), so that version would not count it as better.
- DMap is also used to find mesh errors that are left out of the scoring, always together with a COLMAP-based model. This may favour C2 slightly.
- DMap's weights are for noncommercial use only.
