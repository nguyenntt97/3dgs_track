# Robot-height views

Do repair techniques fix views from about 0.45 m in a room recorded from head height? Design and rules: [PLAN.md](PLAN.md). Results: `outputs/robot_height_views/summary.md`.

```bash
R=office_view2; M=data/robot_height_views/models/$R; RADE=/media/nguyen/conda/envs/radegs/bin/python; DIFIX=/media/nguyen/conda/envs/difix/bin/python
E=experiments/static_scene/studies/robot_height_views
$RADE $E/prepare.py $R                                   # training set, held-out photos, split_<room>.json, projection check
$RADE $E/labels.py $R                                    # seen / steep / never labels (CPU)
$RADE experiments/static_scene/studies/preprocessing_benchmark/train_seeded.py 0 -s $PWD/data/robot_height_views/scenes/$R/base -m $PWD/$M/base_s0 \
  -r 1 --use_decoupled_appearance 3 --iterations 30000 --save_iterations 30000 --test_iterations 30000 --checkpoint_iterations 999999
$RADE $E/render.py $R $M/base_s0 30000
$DIFIX $E/repair_post.py $R $M/base_s0 $M/difixpost_s0   # needs about 15 GB of GPU memory
bash $E/run_pilot.sh $R 0                                # cont, high30, low30, difix3d
$RADE $E/score.py $R cont_s0=$M/cont_s0 low30_s0=$M/low30_s0
$RADE $E/compare.py $R cont_s0 low30_s0
```

- The `difix` environment sits on top of `radegs`, with diffusers 0.25.1, transformers 4.38.0, peft 0.9.0 and accelerate 0.25.0.
- Weights: `nvidia/difix_ref`, research and evaluation use only. Its pipeline file comes from the Difix3D repository, in `data/robot_height_views/weights/code/`.
- Held-out photos are opened only by `score.py`, and by the check at the end of `prepare.py`.
