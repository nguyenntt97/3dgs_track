# B3: COLMAP and DMap starting points together

**Verdict: not adopted, by a narrow margin.** Both main numbers improve, but the robot-height PSNR guard fails: -0.095 dB, where the limit is 0.088 dB. COLMAP's points (B1) stay the reference.

**Change against B1:** DMap's points from all training photos, thinned to one per 2 cm cell, are added to COLMAP's points. Cameras are COLMAP's. RaDe-GS, 30,000 steps, seeds 0 to 2. Commands: `make_scene.py ROOM B3 --cams colmap --points both`, `train.sh B3 "0 1 2" "office_view2 office1b apartment kitchen"`, `compare.py E1 B3`.

| Change against B1 | Mean | Twice the seed spread | Rule | office_view2 | office1b | apartment | kitchen |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Robot-height pixels more than 5 cm off (**main**) | **-0.75 points** (95% interval -1.16 to -0.36) | 0.68 | **better** | +0.36 | -0.35 | -1.87 | -1.14 |
| Free-floor agreement (**main**) | **+0.83 points** | 0.82 | **better** | -0.07 | +1.74 | +1.54 | +0.12 |
| Test routes found | +3.2 points | 2.8 | better | 0.0 | +5.2 | +7.3 | +0.2 |
| PSNR, robot height (guard) | **-0.095 dB** | 0.088 | **worse** | -0.19 | -0.04 | +0.05 | -0.20 |
| PSNR, head height (guard) | +0.35 dB | 0.04 | better | +1.44 | -0.02 | -0.04 | +0.02 |
| LPIPS (guard), robot / head height | -0.001 / -0.005 | 0.001 / 0.001 | same / better | | | | |

Full table: [raw/B3_vs_E1.txt](raw/B3_vs_E1.txt). Against B2 alone, the main numbers are the same and LPIPS is better: [raw/B3_vs_B2.txt](raw/B3_vs_B2.txt).

**Limits**

- All three margins are thin, so three seeds do not settle them. The spread itself is estimated from three seeds.
- The free-floor gain depends on the metric version. With the first version (obstacles up to 30 cm deep, see [PLAN.md](../PLAN.md)) there is no change (-0.04 points).
- The head-height PSNR gain comes from office_view2 alone.
- The mesh was made from the same photos and cameras, so it favours COLMAP.
