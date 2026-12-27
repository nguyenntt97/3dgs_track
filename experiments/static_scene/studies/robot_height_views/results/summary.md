# Robot-height views: four rooms

**Status, 2026-12-27 07:45: paused.** Three seeds for office_view2, two for office1b, apartment and kitchen. Seed 2 of those three rooms is missing, so the three-seed rule is not met yet.
Continue with `bash experiments/static_scene/studies/robot_height_views/run_full.sh` (about 1 h 50 min), then `summarize.py`. All numbers: `all_rooms.txt`. Pictures, local only: `outputs/robot_height_views/<room>.jpg`.

Held-out low photos. Gains are over Cont (extra training only), with 95% intervals over spots.

| Room | Cont, low / head height | Low30 PSNR gain | Low30 LPIPS gain | DifixPost PSNR gain | DifixPost LPIPS gain |
| :--- | :--- | :--- | :--- | :--- | :--- |
| office_view2 | 21.83 / 28.58 dB | +2.02 [1.38, 2.75] | +0.021 | -0.08 [-0.39, 0.20] | +0.082 |
| office1b | 24.13 / 31.01 dB | +1.36 [0.79, 1.98] | +0.012 | +0.67 [0.36, 0.93] | +0.106 |
| apartment | 26.39 / 31.82 dB | +0.91 [0.69, 1.16] | +0.011 | -0.24 [-0.54, 0.05] | +0.067 |
| kitchen | 26.10 / 31.97 dB | +1.20 [1.01, 1.39] | +0.011 | -0.54 [-0.68, -0.39] | +0.059 |
| **Mean** | 24.61 / 30.85 dB | **+1.37** | +0.014 | -0.05 | **+0.078** |

- Low views are 5.4 to 6.9 dB worse than head-height views. 1.3 to 2.0% of low pixels show surfaces no training photo saw.
- High30 gains 0.04 dB on average, so Low30 helps because the photos are low, not because there are more of them.
- DifixPost lowers SSIM in every room (-0.009 to -0.031). It fails the PSNR guard in kitchen and apartment, so it is not adopted.

# Where the low-view error comes from

Checked on 2026-12-27 with `diagnose.py`, seed 0 of each room. All numbers: `diagnosis.txt`. This used the held-out photos, so it explains results and must not be used to choose settings.

- **Most error is on surfaces the training photos saw well:** 78 to 90% of the squared error, in every room (Base). Showing Difix only on steep and never-seen pixels would change PSNR by -0.03 to -0.08 dB.
- **Stray Gaussians in front of surfaces carry part of it,** much in office1b and little in kitchen. "In front" means more than 5 cm and more than 5% nearer than the mesh.

| Room | Well-seen low pixels with the model in front | Their share of the well-seen error, Base | Same pixels after Low30 | Share of error after Low30 |
| :--- | :--- | :--- | :--- | :--- |
| office_view2 | 4.2% | 24.9% | 4.3% | 19.4% |
| office1b | 16.0% | 40.2% | 16.1% | 36.3% |
| apartment | 5.9% | 12.5% | 5.9% | 12.4% |
| kitchen | 1.7% | 9.4% | 1.7% | 4.2% |

- **Low photos repaint these Gaussians but do not move them.** The share of pixels stays the same.
- **Possible gain on top of Low30:** if well-seen pixels with wrong depth were as good as those with right depth, well-seen pixels would gain 0.1 to 1.2 dB. This is an optimistic ceiling: pixels with wrong depth may also be harder.
- **The finest view-dependent colour is learned for head height only.** The third colour degree adds 1.2 to 1.6 dB at head height and -0.2 to +0.2 dB from low down. Removing it is not a fix.
- **Corrected on 2026-12-28.** The mesh lacks some surfaces, such as a white tabletop, and the first version counted these as model errors (5 to 19% in front, 19 to 48% of the error, up to 2.3 dB). The numbers here leave them out, see `disputed.py` in [geometry_pipeline](../../geometry_pipeline/PLAN.md) and [diagnosis_corrected.txt](diagnosis_corrected.txt). [diagnosis.txt](diagnosis.txt) is the first version.
- **Limit:** at head height 2 to 22% of pixels are also "in front", but there they do little harm.

# Pilot (one seed)

Room office_view2, **one seed**: a pilot, not a conclusion. 33 low photos and 99 head-height photos from 11 spots that no variant was trained on.

| Variant | Low PSNR | Low SSIM | Low LPIPS (lower is better) | Head-height PSNR | Head-height LPIPS |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Base | 21.86 | 0.783 | 0.417 | 28.48 | 0.284 |
| Cont (control) | 21.76 | 0.783 | 0.411 | 28.49 | 0.276 |
| High30 (control) | 21.84 | 0.785 | 0.411 | 28.63 | 0.275 |
| Low30 | **23.77** | **0.809** | 0.391 | 28.55 | 0.276 |
| DifixPost | 21.70 | 0.752 | **0.330** | 28.72 | 0.193 |
| Difix3D | 21.95 | 0.785 | 0.401 | 28.42 | 0.280 |

Gain over Cont on low photos, 95% interval over spots (`pilot_office_view2.txt`): Low30 +2.01 dB [1.38, 2.73] and 0.021 LPIPS [0.015, 0.026];
DifixPost -0.06 dB [-0.39, 0.24] and 0.081 LPIPS [0.070, 0.093]; Difix3D +0.19 dB [-0.05, 0.45] and 0.011 LPIPS [0.008, 0.013].

- Only 1.3% of low pixels show surfaces no training photo saw, and 2.3% only at a steep angle. 88% were seen well; the mesh has holes in the other 8%, which carry no label.
- DifixPost removed the underside of a desk and changed a bench's pattern (`pilot_office_view2.jpg`: photo, Cont, Low30, DifixPost, Difix3D).
- Time: Base 10.6 min, continuations 5, Difix3D 16. Difix takes 1.1 s per image and 14.6 GB, so it cannot run live in a simulator.
- Limits: one seed, one room, poses solved with the low photos included, sharper photos than ours.
