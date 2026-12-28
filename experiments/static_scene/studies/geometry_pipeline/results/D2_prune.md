# D2: removing stray Gaussians during training

**Verdict: adopted.** Free-floor agreement rises by 2.2 points, six times the seed spread. Depth at robot height stays the same, and the image guard holds.

**Change against D1:** at steps 15,000, 20,000 and 25,000, a Gaussian is removed if it lies more than 5 cm and 5% in front of DMap's surface in at least three training photos, and in more photos than those where it lies on the surface. No low or held-out photo is used. COLMAP's cameras and points, no depth loss, RaDe-GS (A1, B1, C1, E1), 30,000 steps, seeds 0 to 2. Commands: `GUIDE=prune SCENE=B1 TRAINER=<study>/train_guided.py bash train.sh D2 "0 1 2" "office_view2 office1b apartment kitchen"`, `compare.py E1 D2`.

| Change against D1 | Mean | Twice the seed spread | Rule | office_view2 | office1b | apartment | kitchen |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Robot-height pixels more than 5 cm off (**main**) | -0.15 points (95% interval -0.41 to +0.08) | 0.70 | same | +0.09 | -0.29 | -0.52 | +0.11 |
| Free-floor agreement (**main**) | **+2.15 points** | 0.72 | **better** | +0.02 | +5.13 | +3.42 | +0.02 |
| Free floor wrongly blocked | -2.13 points | 0.68 | better | 0.00 | -5.09 | -3.42 | -0.01 |
| Test routes found | +6.3 points | 2.4 | better | +0.2 | +9.0 | +15.7 | +0.2 |
| Real obstacles missed next to free floor | -0.35 points | 0.56 | same | -0.19 | -0.92 | -0.10 | -0.20 |
| PSNR, robot / head height (guard) | +0.04 / -0.01 dB | 0.06 / 0.07 | same / same | -0.04 / +0.11 | +0.19 / -0.01 | +0.07 / -0.02 | -0.05 / -0.12 |
| LPIPS, robot / head height (guard) | -0.001 / +0.001 | 0.001 / 0.001 | same / same | | | | |

Full table: [raw/D2_vs_E1.txt](raw/D2_vs_E1.txt).

- It removes 2 to 4% of the Gaussians, almost all at the first of the three steps (seed 0).
- The first version of the free-floor metric gives the same verdict (+2.12 points).

**Limits**

- The gain comes from office1b and apartment, the two rooms with much wrongly blocked floor.
- It does not repair wrong depth. C2 does that better, see [C2](C2_depth_guidance.md).
- In kitchen, PSNR at head height and LPIPS get slightly worse (-0.12 dB, +0.005). The guard looks at the mean of the four rooms.
- The free-floor numbers have no 95% interval, because each model gives one map per room. Only the seed spread is checked.
- DMap's weights are for noncommercial use only.
