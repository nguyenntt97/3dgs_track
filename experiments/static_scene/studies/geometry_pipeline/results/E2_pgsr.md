# E2: PGSR as the backbone

**Verdict: rejected.** Worse than RaDe-GS on both main numbers in all four rooms. Stopped after one seed by the early-stop rule in [PLAN.md](../PLAN.md).

**Change against E1:** PGSR (commit de24f1a, published settings, exposure compensation on) instead of RaDe-GS. COLMAP's cameras and points (A1, B1), 30,000 steps, seed 0. Commands: `SCENE=B1 TRAINER=<study>/train_pgsr.py bash train.sh E2 0 "office_view2 office1b apartment kitchen"`, `compare.py E1 E2`.

| Change against E1 | Mean | office_view2 | office1b | apartment | kitchen |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Robot-height pixels more than 5 cm off (**main**, lower is better) | **+7.2 points** (95% interval +6.1 to +8.3) | +8.6 | +9.1 | +7.3 | +3.8 |
| Free-floor agreement (**main**, higher is better) | **-7.3 points** | -8.9 | -18.7 | -1.5 | -0.2 |
| Test routes found | -33 points | -69 | -53 | -9 | 0 |
| PSNR, robot height | -0.38 dB | -0.50 | -0.35 | -0.43 | -0.23 |
| PSNR, head height | -0.39 dB | -0.06 | -0.76 | -0.38 | -0.37 |

Full table: [raw/E2_vs_E1.txt](raw/E2_vs_E1.txt).

**Limits**

- One seed, and PGSR's published settings without any tuning for these rooms.
- Depth and images come from PGSR's own renderer, because it defines depth by its planes. The floor map uses the same tool and settings as for RaDe-GS. Those settings were chosen on a RaDe-GS model.
- Training took 34 to 57 minutes per room on a shared GPU, against about 18 to 23 for RaDe-GS.
- PGSR's code is for research use only.
