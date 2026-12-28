# Results index: geometry pipeline

Question, flow chart and metrics: issue #6. Four public rooms. **Trial** numbers come from 48 photos per room, one run and no 3DGS training. **Training** numbers are changes against the baseline. Decided so far: COLMAP's cameras and points (A1, B1), pruning (D2) and RaDe-GS (E1). C2 waits for a decision on the image guard.

| ID | Candidate | Status | Main number (range over four rooms) | Result |
| :--- | :--- | :--- | :--- | :--- |
| **A** | **Cameras** | | Median position error | |
| A1 | COLMAP | reference | – | – |
| A2 | DMap | not adopted | 0.1 to 0.2 cm with all photos. Training, three seeds: main numbers the same, head-height PSNR 0.33 dB lower | [A2](A2_dmap.md) |
| A3 | GGPT, matching + bundle adjustment | rejected | 0.2 to 0.5 cm in three rooms, 35 cm in office1b | [A3](A3_ggpt.md) |
| A4 | VGGT-Omega alone | rejected | 14 to 20 cm | [A4](A4_vggt_omega.md) |
| **B** | **Starting points** | | Gaps covered / points within 5 cm of the mesh | |
| B1 | COLMAP | reference | 0% by definition / 98 to 99% | [raw](raw/) |
| B2 | DMap | rejected | Trial 69 to 80% / 85 to 95%. Training, three seeds: main numbers the same, robot-height PSNR 0.12 dB lower | [B2](B2_dmap_points.md) |
| B3 | COLMAP + DMap | not adopted | Training, three seeds: 0.75 points fewer bad pixels, free-floor agreement 0.83 points higher, but robot-height PSNR 0.095 dB lower (limit 0.088) | [B3](B3_both_points.md) |
| B4 | VGGT-Omega depth, COLMAP cameras | rejected | Trial 70 to 75% / 77 to 92%. Training, one seed: 2.6 points more bad pixels, free-floor agreement 3.6 points lower | [B4](B4_omega_depth.md) |
| B5 | GGPT | rejected | 7% of points within 5 cm in office1b | [B5](B5_ggpt_points.md) |
| **C** | **Depth guidance in training** | | not set yet | |
| C1 | None | reference | – | – |
| C2 | Loss toward DMap's depth | decision open | Training, three seeds: 3.2 points fewer bad pixels, free-floor agreement 3.2 points higher, but head-height PSNR 0.11 dB lower (limit 0.05) | [C2](C2_depth_guidance.md) |
| **D** | **Cleanup** | | not set yet | |
| D1 | None | reference | – | – |
| D2 | Prune stray Gaussians (issue #5) | **adopted** | Training, three seeds: free-floor agreement 2.2 points higher, bad pixels and image quality the same | [D2](D2_prune.md) |
| **E** | **Backbone** | | not set yet | |
| E1 | RaDe-GS | reference | – | – |
| E2 | PGSR | rejected | Training, one seed: 7.2 points more bad pixels, free-floor agreement 7.3 points lower | [E2](E2_pgsr.md) |
| **F** | **Low photos** | | not set yet | |
| F1 | None | reference | – | – |
| F2 | 30 real low photos | rejected | Training on top of D2, one seed: main numbers no better, robot-height PSNR 1.6 dB higher | [F2](F2_low_photos.md) |

**Gaps:** surface more than 10 cm from every COLMAP starting point, 17 to 29% of the surface. **Raw output** of the scorer: [raw/](raw/). **Local only:** predictions and point clouds in `data/geometry_pipeline/`.
