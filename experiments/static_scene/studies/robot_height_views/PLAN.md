# Plan: do repair techniques fix robot-height views?

Written 2026-12-27. Track: static_scene. Problem: S-P6. Idea: S-I11, with S-I10 as the reference. Issues: #3 (step C), #4. Approved 2026-12-27: dataset, Difix weights, and the pilot (steps 1 to 3). Step 4 approved the same day, without Difix3D. Steps 5 and 6 are not approved.

**Status:** steps 1 to 3 done. Step 4 paused at 07:45 on 2026-12-27: seed 2 of office1b, apartment and kitchen is missing. The gap is real, and both Difix variants beat Cont on LPIPS, so neither stop condition applies. See [results/summary.md](results/summary.md).

**Added 2026-12-27, after the results:** `diagnose.py` checks where the low-view error comes from. It found wrong depth on well-seen surfaces, which leads to idea S-I13 (issue #5). That needs its own plan and approval.

## Question

A 3DGS room is trained on photos taken at head height. How much does each repair technique improve views from about 0.45 m, measured
against real photos taken there, and how does that compare with simply adding a few low photos?

**Not in scope:** claims about our own room (it has no low photos until #4), segmentation and asset replacement (S-I12), CroCoDL (a later realism check).

## Data

[Eyeful Tower](https://github.com/facebookresearch/EyefulTower) (MIT licence): a rig photographs each spot from many heights at once, so head-height and robot-height photos share poses and scale.

| Room | Rig spots | Training heights (rig cameras 19 to 27) | Low test heights (rig cameras 10 to 12) |
| :--- | :--- | :--- | :--- |
| office_view2 (pilot, used for all settings) | 67 | 1.12 to 1.53 m | 0.44 to 0.50 m |
| office1b | 71 | 1.12 to 1.55 m | 0.45 to 0.53 m |
| apartment | about 180 | 1.11 to 1.53 m | 0.44 to 0.62 m |
| kitchen | 318 | 1.18 to 1.71 m | 0.34 to 0.45 m |

Our recording was made at 1.17 to 1.67 m and the robot camera is at 0.43 m, so the gap is similar.

- **Split:** every sixth spot along the capture order is held out completely, all heights. The other spots are for training. The split file is stored in this folder.
- **Training photos:** at most 100 spots (900 photos) per room, evenly spaced, to fit GPU memory. Photos at 1/8 size, already undistorted, cropped to about 704 × 1088.
- **Reserved:** 30 head-height photos at training spots are kept out of Base, for the High30 control.
- **Unused:** all other rig heights, so nothing between 0.53 and 1.11 m helps any variant.
- **Start points:** only COLMAP points seen by at least two training photos.

## Variants

All share one Base per room and seed. Every trained variant continues from that Base for the same 10,000 steps, so differences come from the added images.

| ID | Change | Why |
| :--- | :--- | :--- |
| Base | RaDe-GS, 30,000 steps, head-height photos only | What we have today |
| Cont | Base + 10,000 steps, nothing added | Control for the extra training |
| High30 | Cont + the 30 reserved head-height photos | Control for the extra images |
| Low30 | Cont + 30 real low photos at training spots | What a short low recording (#4) would give |
| DifixPost | [Difix](https://github.com/nv-tlabs/Difix3D) (`difix_ref`) applied to Base's rendered low views; model unchanged | Cheapest use: repair at viewing time |
| Difix3D | Cont + low renders at training spots, repaired by Difix, moved down from head height in steps | The full published method: one consistent model |

**Second technique, decided after the pilot:** [FreeFix](https://github.com/hyzhou404/FreeFix) (MIT, SDXL, no training of the diffusion model). It beat Difix3D+ in its own paper but is
tied to its own splat code, so it needs more integration. GSFix3D is held back: its repository shows no licence, and Eyeful's mesh, which it can take as input,
was built with the low photos and would leak the answer.

## Metrics

One scorer for all variants, on the same held-out photos, after the usual color fit.

- **Primary:** LPIPS on held-out low photos.
- **Guard:** PSNR on the same photos must not get worse than Cont by more than twice the seed spread. A repair that looks sharp but is wrong fails here.
- **Also reported:** SSIM; the same scores on held-out head-height photos; all scores split into pixels *seen*, *seen only at a steep angle* and *never seen* from
  the training spots, using the mesh for this labelling only; seconds per image; GPU memory; side-by-side pictures.
- **Adopt if:** the rule in [evaluation.md](../../../../memory/evaluation.md): better LPIPS than Cont by more than twice the seed spread, 95% interval above zero, and no room worse.
  Intervals resample held-out spots, not photos.

## Steps

| # | Deliverable | Stop and report if |
| :--- | :--- | :--- |
| 1 | Prepare the four rooms and the split; check that projected points land on the photos | Poses or undistortion are off |
| 2 | Pilot, office_view2, seed 0: Base scored low and high | The low views are within 1 dB PSNR and 0.02 LPIPS of the high views: there is no gap to repair |
| 3 | Pilot: all other variants. Report with pictures, and decide on FreeFix | Neither DifixPost nor Difix3D beats Cont on LPIPS |
| 4 | Four rooms, three seeds. Settings frozen after step 3 | – |
| 5 | Fewer photos: Base, Cont and the best repair on one third of the spots in apartment, three seeds | – |
| 6 | **Your evaluation on our room:** the same 0.43 m camera path through `oic_5f_ais` seq1, as side-by-side videos of the current model and each repair, seed 0 | – |

Step 6 has no ground truth, so it gives an impression and no score.

## Cost

| Item | Amount | GPU time |
| :--- | :--- | :--- |
| Pilot (steps 2 and 3) | 1 Base + 4 continuations | about 1 h |
| Step 4 | 11 more Base + 44 more continuations | about 10.5 h |
| Step 5 | 3 Base + 6 continuations | about 2 h |
| Step 6 | 2 continuations | about 20 min |
| Repairing images, scoring, labelling | | about 1.5 h, a guess until the pilot |
| **Total** | **15 Base + 56 continuations** | **about 15 h** |

- **Basis:** a 30,000-step run on our recording took 11 to 25 minutes, so 24 minutes is used per Base and 8 per continuation. The pilot gives real figures, and step 4 waits for them.
- **Disk:** about 45 GB: dataset 7.5, Difix weights 5.2, models about 30. 401 GB is free.
- **Measured in the pilot:** Base 10.6 min, continuation 5, Difix3D 16 with 168 repaired images (about 26 expected in the larger rooms). Step 4 is then about 10 h, or 6 h without Difix3D.
- **FreeFix** is not included. It would need its own estimate.

## Risks

| Risk | Handling |
| :--- | :--- |
| Eyeful's poses and points were solved with the low photos too | Points are filtered; the poses cannot be. Same for all variants, and stated in the report |
| Eyeful is sharper and evenly covered; ours is a moving headset | Step 5 tests fewer photos. Blur is not covered |
| Difix was trained on DL3DV scenes, which may resemble these rooms | Stated as a limit |
| Difix licence allows research and evaluation only | Not used in anything released. NVIDIA Fixer is the replacement to check if a repair is adopted |
| Difix invents surfaces | *Never seen* pixels are scored separately, and repaired images never define obstacles |
| The image links of our own training set are broken: they point to the data drive's old folder | Needed only for step 6. Build a new copy with correct links under `data/robot_height_views/`; the old one is not touched |
| Continuing from a saved model restarts the optimizer | The same for all variants, with Cont as the control |
