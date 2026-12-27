# B4: VGGT-Omega depth with COLMAP cameras

**Verdict: rejected.** A 3DGS trained from these points has worse geometry than one trained from COLMAP's points, in all four rooms. Stopped after one seed by the early-stop rule in [PLAN.md](../PLAN.md).

**Change against B1:** VGGT-Omega's depth for 48 photos, placed with COLMAP's cameras. Each photo's depth gets one scale from the COLMAP points it sees. The least confident fifth of the pixels is dropped.

## Training result

RaDe-GS, 30,000 steps, seed 0, against the baseline (B1) with the same seed. Command: `train.sh B4 0 "office_view2 office1b apartment kitchen"`, then `compare.py E1 B4`.

| Change against B1 | Mean | office_view2 | office1b | apartment | kitchen |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Robot-height pixels more than 5 cm off (**main**, lower is better) | **+2.6 points** (95% interval +1.6 to +3.6) | +3.9 | +2.1 | +2.2 | +2.1 |
| Free-floor agreement (**main**, higher is better) | **-3.6 points** | -5.1 | -9.7 | +0.6 | -0.1 |
| Test routes found | -17 points | -30 | -44 | +4 | +1 |
| PSNR, robot height | -0.10 dB | -0.05 | -0.12 | -0.09 | -0.15 |
| PSNR, head height | -0.02 dB | +0.19 | +0.05 | -0.25 | -0.05 |

Full table: [raw/B4_vs_E1.txt](raw/B4_vs_E1.txt). A likely cause is that the points are less accurate than COLMAP's, but this was not tested.

## Trial result

| Room | Gaps covered | Surface covered | Points within 5 cm of the mesh | Median distance |
| :--- | :--- | :--- | :--- | :--- |
| office1b | 70.3% | 92.4% | 85.2% | 1.8 cm |
| office_view2 | 74.6% | 91.9% | 79.3% | 2.3 cm |
| apartment | 74.2% | 91.2% | 92.4% | 1.4 cm |
| kitchen | 72.2% | 83.8% | 76.8% | 2.2 cm |

**Limits:** one training seed, so the size of the loss is uncertain. The points come from 48 photos per room only. For the trial, as in B2. One scale per photo cannot fix depth that is bent within a photo.
