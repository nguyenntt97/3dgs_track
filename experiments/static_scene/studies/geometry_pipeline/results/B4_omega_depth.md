# B4: VGGT-Omega depth with COLMAP cameras

**Verdict: open, trial passed.** Covers the gaps as well as DMap, but with less accurate points.

**Change against B1:** VGGT-Omega's depth for 48 photos, placed with COLMAP's cameras. Each photo's depth gets one scale from the COLMAP points it sees. The least confident fifth of the pixels is dropped.

| Room | Gaps covered | Surface covered | Points within 5 cm of the mesh | Median distance |
| :--- | :--- | :--- | :--- | :--- |
| office1b | 70.3% | 92.4% | 85.2% | 1.8 cm |
| office_view2 | 74.6% | 91.9% | 79.3% | 2.3 cm |
| apartment | 74.2% | 91.2% | 92.4% | 1.4 cm |
| kitchen | 72.2% | 83.8% | 76.8% | 2.2 cm |

**Limits:** as in B2. One scale per photo cannot fix depth that is bent within a photo.
