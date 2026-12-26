# Structure rules

## Two tracks

| Track | Covers |
| :--- | :--- |
| `static_scene` | Static 3DGS reconstruction of places: capture, sync, camera poses, geometry, appearance |
| `human_avatar` | Dynamic reconstruction of people: avatar, body pose, clothing motion, tracking |

Both aim at assets for physical AI simulation. Work that serves both goes in the track whose problem it answers; the other track links to it.

## What goes where

| Content | Place |
| :--- | :--- |
| Problems, with evidence and a target | `experiments/<track>/problems.md` |
| Ideas, each tied to a problem | `experiments/<track>/ideas.md` |
| List of studies and their status | `experiments/<track>/README.md`, and nowhere else |
| One experiment: plan, instructions, scripts | `experiments/<track>/studies/<study>/` |
| Code that more than one study uses | `src/` |
| Tables, plots, reports | `outputs/<study>/` |
| Datasets, models, predictions | `data/<study>/` (data drive) |
| Notes on papers | `survey/` |
| Rules | `memory/` |

## From problem to result

1. **Problem.** Add it to `problems.md`: what fails, the evidence, and a measurable target.
2. **Idea.** Add it to `ideas.md`: the problem it answers, why it should work, and the cheapest test that could prove it wrong.
3. **Study.** Copy `experiments/_template/` to `studies/<study>/` and fill in `PLAN.md`. Add a row to the track README with status `planned`.
4. **Approval.** The user approves the plan before any long run ([what counts](compute_and_data.md#ask-the-user-first)).
5. **Run.** Set the status to `running`. If the plan changes, edit `PLAN.md` and say why.
6. **Close.** Write `outputs/<study>/summary.md`, put the result in one line in the track README, and update the idea and the problem.
   A failed idea stays listed with its result, so nobody tries it again by accident.

**Status values:** `planned`, `running`, `paused`, `done`, `dropped`. Ideas use `open`, `testing`, `adopted`, `rejected`.

## Names

- Study folders: short `snake_case` that says what is tested, for example `quest_refinement`. No dates, no `test2` or `final`.
- The study name is the same under `studies/`, `outputs/` and `data/`. Never rename a study once it has results.
- Problems are `S-P1`, `S-P2` … in the static track and `H-P1` … in the human track. Ideas are `S-I1`, `H-I1` …. Numbers are never reused.

## Inside a study

- `PLAN.md`: question, variants, metrics, stop conditions, cost. Written before the first run.
- `README.md`: how to run it, and the rules that keep it fair. Commands work from the repository root unless stated.
- Scripts find the repository with `Path(__file__).resolve().parents[4]`; shell scripts start with `cd "$(dirname "$0")/../../../.."`.
- Importing from another study is allowed only for shared scoring or splits. When a third study needs the same code, move it to `src/`.
- Runs can be restarted, and finished steps are skipped.

## Older work that does not fit

- `dmap_vs_ggpt` and `quest_refinement` have no `PLAN.md`. Their design is in their `README.md`.
- Option 1 writes to `outputs/option1_full/` and `outputs/option1_pbr_v2/`. New runs use `outputs/option1_avatar/<run>/`.
- DeepBA lives in `src/deepba/` with its runs in `data/deepba_runs/`, without a study folder.
