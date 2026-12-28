# Owner model tracking: guide for the agent that starts it

Read this first, then the [plan](PLAN.md). The plan is a **draft**. No code exists yet and nothing has been run.

**This repository is public.** Never commit host names, internal paths, internal project names or results from other projects. In public files, write
"our own robot recordings" and nothing more specific. The user gives you the data locations in the prompt; keep them out of Git.

## Goal of the first session

Answer one question: **do a person's own bone lengths improve distance when only the legs are visible?** It needs no avatar and no training.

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
| **First** | One simulated robot clip | Distance and pose, if true positions were saved | Use the real clip only |
| **First** | One real robot clip with its raw camera file | Distance at the real camera height, if depth was recorded | Use simulation only, and say so |
| If needed | Robot motion log | Camera tilt for the floor distance (D2) | Skip D2 |
| If needed | MVHumanNet, 18 GB | Checking code and leg pose | Not essential |
| Avatar stage | An existing avatar on an SMPL-X body | Saves building one | Build A1 or A3 |
| Identity stage | Earlier identity results | Numbers to beat | Rerun only if a comparison needs them |

If neither first clip can be reached, stop and ask the user.

For each clip, record: image size, intrinsics, depth and its unit, camera height and tilt, true positions, and how time is stored.

**Reproducing an earlier result:** read its report first and prefer its saved output to a new run. If a rerun does not match, report the gap and
stop. Do not tune until it matches.

**MVHumanNet:** load it with `_load_cameras` and `load_smpl_frame` from
[mvhumannet_dataset.py](../../../../src/option1/mvhumannet_dataset.py), which apply the camera scale. The vertical axis points **down**, although a
comment there says "Z-up".

## First experiment

1. Keep the frames where the upper body is cut off and the true distance is known.
2. Get body points with C1 (NLF) or C2 (SAM 3D Body), whichever license the user accepts.
3. Compute distance on the same frames with D4 (constant), D3 (generic body), D1 (own bone lengths) and D2 (D1 and floor contact).
4. Report the median error in cm for 1 to 1.5, 1.5 to 2 and 2 to 3 m, with the number of frames, and leg joint error where truth exists.

- Bone lengths come from the simulated body or a separate full-body clip, **never from the test frames**.
- Depth is never an input when it is also the truth.
- With fixed bone lengths, a shorter stranger looks like the registered person farther away. D1 alone says nothing about identity.

**Stop and report if** the leg points are unstable at 1 to 2 m, or D1 does not beat both D3 and D4. Do not go on to avatars in that case.

## Report back

- What was run, on which clips, and what was missing or skipped
- The distance table, with simulated and real clips apart
- Which clips had depth, true positions and tilt
- Whether the clips were used in earlier development. If so, call the results development results
