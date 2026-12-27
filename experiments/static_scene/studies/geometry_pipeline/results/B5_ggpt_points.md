# B5: GGPT starting points

**Verdict: rejected in the trial, not used for training.** Its points are unusable in one of four rooms, so it cannot pass the rule that no room may get worse.

**Change against B1:** GGPT's final points, from the A3 run with 48 photos.

| Room | Points within 5 cm of the mesh, B5 / B2 | Gaps covered, B5 / B2 |
| :--- | :--- | :--- |
| office1b | **7.1** / 95.0% | 10.8 / 68.7% |
| office_view2 | 76.5 / 85.0% | 77.5 / 72.9% |
| apartment | 90.0 / 95.0% | 68.3 / 68.6% |
| kitchen | 81.5 / 92.0% | 90.0 / 80.3% |

- Its network did not make the points more accurate here: 7.0, 75.2, 90.9 and 85.3% were within 5 cm before it, in the same order.
- Where it works, it covers as much as DMap or more, but its points are less accurate.

**Limits:** one run, 48 photos, and the mesh favours COLMAP.
