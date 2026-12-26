# Refinement ablation: Quest-only 3DGS on `oic_5f_ais` seq1

Do the refinement methods from [our survey](../../../../survey/scene_recon/README.md) improve the 3DGS of the Quest cameras?
Results: `outputs/quest_refinement/`. Bulky files: `data/quest_refinement/`.

| Variant | Change against Q | From the survey |
| :--- | :--- | :--- |
| **Q** | Current Quest-only model: sparse bundle adjustment, where the headset path may only drift slowly | baseline |
| **R** | + rolling shutter: one readout time in the bundle adjustment, renders warped row by row in training | Scene 00, step 4 |
| **F** | + a free pose for every training image, solved together with the points | Scene 02, sparse stage of GGPT |
| **D** | + DMap: dense matching and bundle adjustment on 70 windows; its poses and its points as the start | Scene 02, DMap |
| **RFD** | rolling shutter, free poses and DMap's points together | combination |

Left out: Quest lens refinement (no effect on held-out error in screening), GGPT's point network (behind DMap in nearly every group of
[our pilot](../dmap_vs_ggpt/README.md)), DeepBA (our reproduction did not beat classical bundle adjustment).

## Run

```bash
bash experiments/static_scene/studies/quest_refinement/prepare.sh                              # poses, points, rolling-shutter shifts
bash experiments/static_scene/studies/quest_refinement/run_ablation.sh "Q R F D RFD" "0 1 2"   # train and score; finished runs are skipped
/media/nguyen/conda/envs/dn-splatter/bin/python experiments/static_scene/studies/quest_refinement/compare.py
```

## Rules

- Same split, seeds and training settings as the [preprocessing benchmark](../preprocessing_benchmark/README.md). Held-out images enter
  no solve, no DMap window and no training.
- One in ten tracks is kept out of the free-pose solve and used to check poses.
- Every variant is scored with the camera model it was trained with. Primary score: after fitting only the pose of the held-out image,
  because per-image poses cannot be predicted for an unseen image. Also reported: at the predicted pose.
- A change counts as an improvement when the gain is more than twice the seed-to-seed spread and its 95% interval excludes zero.
