# Experiments

Two lines of work, one structure. Both aim at reconstructions that can be used in physical AI simulation.

| Track | Goal | Start here |
| :--- | :--- | :--- |
| **Static scene** | Turn a recording of a place into accurate 3D Gaussians | [static_scene/](static_scene/README.md) |
| **Human avatar** | Turn multi-camera video of people into moving, trackable Gaussian avatars | [human_avatar/](human_avatar/README.md) |

```
memory/                      rules for all experiments
experiments/
├── README.md                this file
├── _template/               copy this to start a study
├── static_scene/
│   ├── README.md            goal, studies and their status
│   ├── problems.md          what does not work yet, with evidence
│   ├── ideas.md             what to try, each tied to a problem
│   └── studies/<study>/     PLAN.md, README.md, scripts
└── human_avatar/            same layout
outputs/<study>/             tables, plots, summary.md      (not in git)
data/<study>/                datasets, models, predictions  (not in git)
```

## Instructions for AI agents

**Before you start**

1. Read the [rules](../memory/README.md): all the files it lists.
2. Read the README of the track you work in, then its `problems.md` and `ideas.md`.
3. If a study exists for the task, read its `PLAN.md` and `README.md`, and continue there. Do not start a second one.

**While you work**

4. Put new work in the place given by [structure.md](../memory/structure.md). Put nothing loose in `experiments/` or in a track folder.
5. Write `PLAN.md` before code, and get the user's approval before long runs.
6. Compare variants as [evaluation.md](../memory/evaluation.md) says.

**Before you finish**

7. Update the status and one-line result in the track README, and the idea and problem it concerns.
8. Tell the user what was run, what was not, and what failed.

If a rule blocks the task, or two rules disagree, ask the user. Do not work around it.
