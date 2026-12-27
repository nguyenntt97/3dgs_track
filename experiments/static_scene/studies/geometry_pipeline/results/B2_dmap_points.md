# B2: DMap starting points

**Verdict: open, trial passed.** Fills most of COLMAP's gaps with accurate points. Whether this improves the trained 3DGS is not tested.

**Change against B1:** starting points from DMap's fused cloud, from the A2 run with 48 photos. Duplicate points within 1 cm are merged.

| Room | Gaps covered | Surface covered, B1 / B2 | Points within 5 cm of the mesh, B1 / B2 |
| :--- | :--- | :--- | :--- |
| office1b | 68.7% | 66.8 / 92.6% | 99.2 / 95.0% |
| office_view2 | 72.9% | 61.0 / 89.3% | 98.8 / 85.0% |
| apartment | 68.6% | 68.7 / 88.2% | 99.3 / 95.0% |
| kitchen | 80.3% | 52.9 / 87.4% | 98.1 / 92.0% |

**Limits:** COLMAP's points come from the full photo set, DMap's from 48. The mesh was made from the same photos and cameras, so it favours COLMAP. 5 to 15% of DMap's points are more than 5 cm off and could become stray Gaussians.
