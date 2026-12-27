# Plan: which 3DGS pipeline gives the best geometry?

Written 2026-12-27. Track: static_scene. Problems: S-P2, S-P5, S-P6. Idea: S-I14. Issue #6 has the question, candidates and progress. Results: [results/README.md](results/README.md).

**Status:** trial done. The ablation is **not approved**.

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

## Before the pilot

Build the Splat-Nav map tool and the geometry scorer, fix their thresholds, and score the models of `robot_height_views` as the baseline. Then ask for approval.
