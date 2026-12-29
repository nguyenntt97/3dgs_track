# Dynamic human avatar reconstruction

**Goal:** turn synchronized video from several RGB cameras into Gaussian avatars that move, keep their identity over time, and can be used in
physical AI simulation. It should work on people it has never seen, in real time (at most 33–50 ms per frame) and without depth sensors.

[Problems](problems.md) | [Ideas](ideas.md) | [Survey](../../survey/human_recon/README.md) | [Rules](../../memory/README.md)

## Studies

| Study | Problem | Status | Result so far |
| :--- | :--- | :--- | :--- |
| [option1_avatar](studies/option1_avatar/README.md) ([plan](studies/option1_avatar/PLAN.md)) | H-P1, H-P2, H-P3 | planned | Two earlier pilots run at 32 and 59 frames per second, but quality is low and camera estimation failed |
| [owner_model_tracking](studies/owner_model_tracking/README.md) ([plan](studies/owner_model_tracking/PLAN.md)) | H-P3, H-P4, H-P7 | running | Step 1 done: true distance in 89% of the scans where the person is visible ([result](studies/owner_model_tracking/results/step1_truth.md)). Step 2 is next; no tracker run yet |
| [mvhumannet](studies/mvhumannet/README.md) | – | done | Dataloader notebook for MVHumanNet |

## Shared code

- [src/option1/](../../src/option1/), [src/train_option1.py](../../src/train_option1.py), [src/infer_option1.py](../../src/infer_option1.py): the avatar pipeline
- [src/download_mvhumannet.py](../../src/download_mvhumannet.py): data download

## Data

MVHumanNet, subjects 100001–100007 under `data/mvhumannet/`. Training used 100001–100005, validation 100006 and test 100007.
