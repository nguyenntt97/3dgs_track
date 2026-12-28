# F2: adding 30 real low photos

**Verdict: rejected for geometry and navigation.** Neither main number improves. Stopped after one seed by the early-stop rule in [PLAN.md](../PLAN.md). Images at robot height do get much better (+1.6 dB), so it stays useful where the robot's camera image matters.

**Change against F1:** 30 real photos from robot height are added to the training photos. Everything else as in the pipeline so far (A1, B1, C1, D2, E1), 30,000 steps, seed 0. **The reference is D2.** The pruning step does not use the low photos, because DMap has no depth for them. Commands: `make_scene.py ROOM F2 --cams colmap --points colmap --low`, `queue_9.sh`, `compare.py D2 F2`.

| Change against D2 | Mean | office_view2 | office1b | apartment | kitchen |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Robot-height pixels more than 5 cm off (**main**, lower is better) | +0.40 points (95% interval -0.13 to +0.91) | +0.65 | +0.45 | +0.06 | +0.46 |
| Free-floor agreement (**main**, higher is better) | -0.30 points | -0.41 | -0.41 | -0.21 | -0.18 |
| Test routes found | -1.4 points | -2.0 | 0.0 | -3.0 | -0.5 |
| Real obstacles missed next to free floor | +1.2 points | +0.3 | +0.9 | +1.0 | +2.5 |
| PSNR, robot height | **+1.65 dB** | +2.46 | +1.60 | +1.04 | +1.48 |
| PSNR, head height | -0.10 dB | -0.14 | -0.18 | -0.08 | 0.00 |

Full table: [raw/F2_vs_D2.txt](raw/F2_vs_D2.txt).

**Limits:** one seed, so the small losses may be noise. Our own room has no low photos yet.
