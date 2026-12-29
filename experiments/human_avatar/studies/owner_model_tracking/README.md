# Owner model tracking: guide for the agent that starts it

Read this first, then the [plan](PLAN.md). Steps 1 and 2 on public video are approved, later steps are not. **Step 1
is done:** start from its [result](results/step1_truth.md), which has the commands, the frame list and the scorer. No tracker has been run. An earlier avatar (A5) can be rebuilt from `outputs/option1_pbr_v2/best.pt`, which is not in Git.

**This repository is public.** Never commit host names, internal paths, internal project names or results from other projects. In public files, write
"our own robot recordings" and nothing more specific. The user gives you the data locations in the prompt; keep them out of Git.

## Goal of the first session

Steps 1 to 3 of the plan, on **video**: are pose and distance steady over time without lag, and do the person's own bone lengths improve distance when
only the legs are visible? It needs no avatar and no training.

## Ask the user before

- downloading weights (NLF, SAM 3D Body, SMPL-X, LHM++): read each license first and report it;
- long GPU jobs, commits, pushes, or deleting or overwriting anything;
- copying more than about 50 GB.

Treat other machines as read-only.

## Set up

```bash
git clone -b restructure-experiments https://github.com/nguyenntt97/3dgs_track.git
cd 3dgs_track
git submodule update --init third_party/sam-3d-body third_party/RaDe-GS
```

Do not use `--recurse-submodules`: `third_party/vggt` has no entry in `.gitmodules`, and Git stops there.

Read [AGENTS.md](../../../../AGENTS.md) and the [rules](../../../../memory/README.md). The environment paths in them belong to another PC, so create
your own environments.

## Data: take only what the step needs

You may already be on a machine that holds the data, so run `hostname` first. Check size and content before copying. Put copies in
`data/owner_model_tracking/`, which Git ignores.

| When | Data | Use | If it is missing |
| :--- | :--- | :--- | :--- |
| **First** | [TPT-Bench](../../../../survey/human_recon/datasets/tpt_bench.md) sequence 0015, public | Distance and steadiness from 44 cm height. True distance and scorer are ready | Use a robot clip with depth |
| Later | Simulated and real robot clips | Check on the real task | Go on without them |
| If granted | EMDB | Pose against sensors | Pose is then unscored on video |
| If needed | Robot motion log | Camera tilt for the floor distance (D2) | Skip D2 |
| If needed | MVHumanNet, 18 GB | Checking code and leg pose | Not essential |
| Avatar stage | An existing avatar on an SMPL-X body | Saves building one | Build A1 or A3 |
| Identity stage | Earlier identity results | Numbers to beat | Rerun only if a comparison needs them |

If neither TPT-Bench nor a robot clip is available, stop and ask the user.

For each clip, record: image size, intrinsics, depth and its unit, camera height and tilt, true positions, and how time is stored.

**Reproducing an earlier result:** read its report first and prefer its saved output to a new run. If a rerun does not match, report the gap and
stop. Do not tune until it matches.

**MVHumanNet:** load it with `_load_cameras` and `load_smpl_frame` from
[mvhumannet_dataset.py](../../../../src/option1/mvhumannet_dataset.py), which apply the camera scale. The vertical axis points **down**, although a
comment there says "Z-up".

## First experiment

1. Done in step 1: `truth/frames.npz` lists the frames, blocks, boxes and the row that hides the upper body. Tune on dev only.
2. Get body points with C1 (NLF; non-commercial use accepted). Compare G1 (single frames), G2 (filter) and G3 (last second fitted together).
3. With the best of them, compute distance on the same frames with D4 (constant), D3 (generic body), D1 (own bone lengths) and D2 (D1 and floor contact).
4. Report acceleration error, jitter and lag, and the median distance error in cm for 1 to 1.5, 1.5 to 2 and 2 to 3 m with the number of frames.
   Add leg joint error where truth exists.

- Bone lengths come from the simulated body or a separate full-body clip, **never from the test frames**.
- Use past frames only, and remove the camera's own motion before smoothing.
- Depth is never an input when it is also the truth.
- With fixed bone lengths, a shorter stranger looks like the registered person farther away. D1 alone says nothing about identity.

**Stop and report if** the leg points are unstable at 1 to 2 m, or D1 does not beat both D3 and D4. Do not go on to avatars in that case.

## Report back

- What was run, on which clips, and what was missing or skipped
- The distance table, with simulated and real clips apart
- Which clips had depth, true positions and tilt
- Whether the clips were used in earlier development. If so, call the results development results
