# Plan: which 3DGS pipeline gives the best geometry?

Written 2026-12-27. Track: static_scene. Problems: S-P2, S-P5, S-P6. Idea: S-I14. Issue #6 has the question, candidates and progress. Results: [results/README.md](results/README.md).

**Status:** trial done. All steps of issue #6 approved by the user on 2026-12-28. The dataset with laser-scan ground truth still needs the user's choice.

```mermaid
flowchart TD
    P["Photos of the room"] --> A["A. Cameras<br/>today: COLMAP"]
    A --> B["B. Starting points<br/>today: COLMAP"]
    B --> T["3DGS training<br/>E. Backbone, today: RaDe-GS<br/>C. Depth guidance, today: none"]
    F["F. Real low photos<br/>today: none"] --> T
    T --> D["D. Cleanup of stray Gaussians<br/>today: none"]
    D --> M["Splat-Nav map<br/>Gaussians 0.1 to 1.8 m above the floor, flattened to 2D"]
    D --> R["Rendered depth and images<br/>from robot and head height"]
    M --> N["Navigation tests<br/>routes found, walls crossed, wall distance, free floor"]
    R --> G["Geometry tests<br/>depth, floor, agreement between views"]
    R --> I["Guard: image quality<br/>PSNR, LPIPS"]
    X["Mesh or laser scan<br/>reference only"] -.-> N
    X -.-> G
    N --> V{"Better than the current choice,<br/>and images not worse?"}
    G --> V
    I --> V
    V -->|yes| K["Adopt the candidate"]
    V -->|no| O["Keep the current choice"]
    K --> S["Next stage: A, B, C, D, E, F"]
    O --> S
    S --> W["Base pipeline for the bench in #2"]
```

## Rules

- One stage changes at a time, in the order A to F. The winner is carried on.
- The mesh is used for scoring only. Low and held-out photos are never used as input, except the 30 low photos of F2.
- Settings are chosen on photos that are not held out.
- Adoption rule: [evaluation.md](../../../../memory/evaluation.md). Four rooms, three seeds. Geometry and navigation decide, image quality is the guard.

## Trial (done, no training)

```bash
G=experiments/static_scene/studies/geometry_pipeline; DMAP=/media/nguyen/conda/envs/dmap/bin/python
$DMAP $G/trial_omega.py office1b 48 PATH_TO_VGGT_OMEGA_CHECKOUT   # must run first: it chooses the photos
$DMAP $G/trial_dmap.py office1b 48
/media/nguyen/conda/envs/radegs/bin/python $G/score_trial.py office1b 48
```

- DMap gets the lens parameters, VGGT-Omega does not.
- Weights are links in `data/geometry_pipeline/weights/`, because the link in `data/dmap_vs_ggpt/weights/` points to the data drive's old folder.
- Local only: predictions and point clouds in `data/geometry_pipeline/`.

## Scoring (fixed on 2026-12-28, before the first candidate was trained)

`score_model.py` measures, `compare.py` applies the rule.

- **Primary, geometry:** `off5`, the share of pixels in held-out **low** views whose depth is more than 5 cm from the mesh.
- **Primary, navigation:** `iou`, how well the free floor of the Splat-Nav map agrees with the mesh map.
- **Adopt** if one of the two improves by more than twice the seed spread, with the 95% interval above zero and no room worse, and the other does not get worse by more than twice the spread.
- **Changed on 2026-12-28 after the first C2 run (office1b, one seed):** `iou` and `missing` now count only obstacle cells that touch the free floor. The first version went 30 cm deep and counted unreachable cells behind walls, which C2 rightly leaves empty. The old numbers stay in the tables as `iou30` and `missing30`.
- **Guards:** PSNR and LPIPS, low and high, not worse by more than twice the spread.
- **Also reported:** pixels in front of the surface, median depth error, floor height and spread, agreement between views, phantom and missing obstacles, routes found, routes through obstacles, wall distance error.
- **Early stop:** every candidate first runs with seed 0 in all four rooms. If the mean of both primary metrics is no better than the reference, it is rejected there. Otherwise seeds 1 and 2 follow.
- **Pixels scored:** surfaces that the training photos saw, from the labels of `robot_height_views`.

**Where the mesh is wrong.** The mesh lacks some surfaces, for example a white tabletop in office_view2. `disputed.py` leaves out pixels where RaDe-GS (from COLMAP) and DMap agree within 3 cm and both are more than 5 cm from the mesh.
One of the two alone never removes a pixel. Limit: a mistake that both share would be hidden.

**Splat-Nav map** (`splat_map.py`): 5 cm cells, Gaussians as solid ellipsoids at one standard deviation, 0.1 to 1.8 m above a fitted floor plane, flattened to 2D. Two settings were chosen on office_view2, seed 0 of the reference
([calibrate_map.txt](results/raw/calibrate_map.txt)): opacity of at least 0.5, and one filled cell blocks a column. Scored on floor within 1.5 m of a camera spot; robot radius 0.2 m.

## Run

```bash
G=experiments/static_scene/studies/geometry_pipeline; RADE=/media/nguyen/conda/envs/radegs/bin/python
$DMAP $G/run_dmap.py ROOM                  # cameras, points and depth from all training photos; needs up to the whole GPU
$RADE $G/reference.py ROOM                 # what the mesh says about the held-out views and the floor
$RADE $G/disputed.py ROOM                  # places where the mesh is wrong
$RADE $G/make_scene.py ROOM B2 --cams colmap --points dmap
bash $G/train.sh B2 "0" "office_view2 office1b apartment kitchen"
$RADE $G/compare.py E1 B2                  # E1 is the reference, the base models of robot_height_views
```
