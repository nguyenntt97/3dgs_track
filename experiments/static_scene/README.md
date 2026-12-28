# Static scene reconstruction

**Goal:** turn a recording of a static place, made with a headset and other cameras, into 3D Gaussians accurate enough for physical AI simulation.

[Problems](problems.md) | [Ideas](ideas.md) | [Survey](../../survey/scene_recon/README.md) | [Rules](../../memory/README.md)

## Studies

| Study | Problem | Status | Result so far |
| :--- | :--- | :--- | :--- |
| [preprocessing_benchmark](studies/preprocessing_benchmark/README.md) ([plan](studies/preprocessing_benchmark/PLAN.md)) | S-P1, S-P3 | done, except V4 and V6 | Fixing repeated GoPro frames adds 0.7 dB on held-out GoPro views: adopted. Blur filtering: not adopted |
| [quest_refinement](studies/quest_refinement/README.md) | S-P2 | paused | Poses and points for all variants are ready. Only Q, seed 0 is scored; training of R, seed 0 stopped before it finished |
| [robot_height_views](studies/robot_height_views/README.md) ([plan](studies/robot_height_views/PLAN.md)) | S-P6 | four rooms, three seeds done | Four public rooms: low views are 5.5 to 6.9 dB worse than head-height views. 30 real low photos add 1.4 dB on average; Difix looks sharper but adds none and invents surfaces. Stray Gaussians in front of surfaces hold 9 to 40% of the error on well-seen surfaces ([results](studies/robot_height_views/results/summary.md)) |
| [geometry_pipeline](studies/geometry_pipeline/PLAN.md) | S-P2, S-P5, S-P6 | all stages tested in four public rooms; two decisions open | Removing stray Gaussians adds 2.2 points of free-floor agreement at no cost: adopted. DMap depth guidance gives the best geometry but fails the image guard: open. COLMAP and RaDe-GS stay ([results](studies/geometry_pipeline/results/README.md)) |
| [dmap_vs_ggpt](studies/dmap_vs_ggpt/README.md) | S-P2 | paused after the pilot | 33 of 299 sequences. DMap is ahead in most groups; GGPT is ahead on people (4D-DRESS) |

## Shared code

- [src/preprocess/](../../src/preprocess/): audit, gyro sync, frame selection
- [src/ba_sync.py](../../src/ba_sync.py), [src/quest_to_radegs.py](../../src/quest_to_radegs.py): bundle adjustment and dataset build
- [src/deepba/](../../src/deepba/): DeepBA reproduction

## Data

One recording so far: `data/input/oic_5f_ais` seq1, 188 s, Quest 3 and a head-mounted GoPro ([measured facts](../../survey/scene_recon/00_preprocessing_and_sensor_sync/oic_5f_ais.md)).
Nothing here is shown to carry over to other scenes yet.
