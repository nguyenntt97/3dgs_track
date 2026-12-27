# B2: DMap starting points

**Verdict: rejected.** Neither main number improves by more than twice the seed spread, and robot-height PSNR drops.

**Change against B1:** starting points from DMap's fused cloud, from the A2 run with 48 photos. Duplicate points within 1 cm are merged.

## Training result

RaDe-GS, 30,000 steps, seeds 0 to 2, starting from DMap's points from all training photos. Cameras are COLMAP's.

| Change against B1 | Mean | Twice the seed spread | Rule | office_view2 | office1b | apartment | kitchen |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Robot-height pixels more than 5 cm off (**main**) | -0.50 points (95% interval -0.93 to -0.12) | 0.72 | same | +0.97 | +0.08 | -1.97 | -1.10 |
| Free-floor agreement (**main**) | +0.72 points | 0.76 | same | -0.69 | +1.82 | +1.66 | +0.09 |
| PSNR, robot height (guard) | -0.12 dB | 0.05 | **worse** | -0.32 | -0.01 | +0.04 | -0.19 |
| PSNR, head height (guard) | +0.29 dB | 0.05 | same, worse in apartment | +1.26 | -0.01 | -0.09 | +0.01 |

Full table: [raw/B2_vs_E1.txt](raw/B2_vs_E1.txt).

## Trial result

| Room | Gaps covered | Surface covered, B1 / B2 | Points within 5 cm of the mesh, B1 / B2 |
| :--- | :--- | :--- | :--- |
| office1b | 68.7% | 66.8 / 92.6% | 99.2 / 95.0% |
| office_view2 | 72.9% | 61.0 / 89.3% | 98.8 / 85.0% |
| apartment | 68.6% | 68.7 / 88.2% | 99.3 / 95.0% |
| kitchen | 80.3% | 52.9 / 87.4% | 98.1 / 92.0% |

**Limits:** COLMAP's points come from the full photo set, DMap's from 48. The mesh was made from the same photos and cameras, so it favours COLMAP. 5 to 15% of DMap's points are more than 5 cm off and could become stray Gaussians.
