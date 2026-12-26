# Plan: quadruped person-following bench on Gaussian splatting

Written 2026-12-26 as a **draft**. Track: static_scene, together with human_avatar. Problems: S-P4, S-P5, H-P3, H-P6. Idea: to be added after
approval. Approved: **no**. Progress is tracked in [issue #2](https://github.com/nguyenntt97/3dgs_track/issues/2).

## Goal

A bench in which a **quadruped follows a human owner** through a scanned 3DGS room while **other pedestrians** walk around them.

- It covers the features of [Follow-Bench 2.0](https://github.com/MedlarTea/follow-bench-2.0) (FB2; public, MIT, built on CARLA).
- Pedestrians are moved by one of **two interchangeable backends**: a social force model (**SFM**) or our behavior tree (**BT**, Flow2BT).
- Both backends use the same **frontend, adapted from [Splat-Nav](https://chengine.github.io/splatnav/)**, which reads the map directly from the splats.

## Architecture

```
3DGS room ──► Splat-Nav frontend ──► route, waypoint, wall distance + direction
                                            │
scenario (routes, queues, goals) ───────────┤
                                            ▼
                              pedestrian backend: SFM | BT ──► people's motion ──► bodies
                                            ▲                                        │
                                       robot state                                   ▼
quadruped ◄── speed command ◄── follower ◄── color, depth, masks, laser scan ◄── splat renderer
```

| Part | Job | Source |
| :--- | :--- | :--- |
| **Frontend** | Turn splats into free space. Give each person a route, the next waypoint, and distance and direction to the nearest wall | Splat-Nav's grid, A* search and safe corridors, adapted |
| **Scenario layer** | Who starts where, who queues, who crosses, where the owner goes | FB2's scene rules, rewritten to be independent of the backend |
| **SFM backend** | Goal, neighbors and wall → velocity | FB2's `pedestrian_sfm.py` (needs only NumPy) |
| **BT backend** | Waypoint, neighbors and wall → acceleration | Flow2BT in `third_party/generative_bt` |
| **Owner** | Fixed route and speed, identical for both backends | FB2 rule: the crowd never pushes the owner |
| **Quadruped** | Stage 1: moving base with speed limits. Stage 2: Unitree Go2 with leg physics in MuJoCo | MuJoCo Menagerie model |
| **Follower** | Observation → forward and turning speed, as in FB2 (sideways optional) | Plug-in with FB2's `reset()` / `act(obs)` form |

**Backend contract:** `step(state) -> velocity (N, 2)`. `state` holds, per person: id, position, velocity, waypoint, preferred speed, neighbors
(with a flag for the robot), wall distance, wall direction and time step. The BT's acceleration is integrated inside its wrapper. Speed limits,
time step and logging are shared.

### What must change in Splat-Nav

| Splat-Nav today | Needed here |
| :--- | :--- |
| Plans for a flying sphere in 3D | People and robot on a floor: use only Gaussians 0.1 to 1.8 m above it, flattened to 2D |
| Ignores opacity, so faint floating Gaussians become walls | Remove faint and stray Gaussians first |
| One robot, one path per call | Plan each route once, keep it, and look up waypoints every step |
| Returns no wall distance for a point | Compute a distance map from its grid |
| Loads Nerfstudio models | Small loader for our RaDe-GS files |
| Static map only | Moving people are left to the backends, never to the map |

## Feature checklist against FB2

| FB2 feature | Here | Milestone |
| :--- | :--- | :---: |
| Follow a chosen person; back, left and right side; adjustable distance (1.5 m) | Same | M4 |
| Success, collision, target loss, visibility, comfort and smoothness metrics | Same definitions, run through FB2's own scorer | M4 |
| End of episode: route done, collision, target too far, time limit | Same | M4 |
| Plug-in followers | Same `reset()` / `act(obs)` form | M4 |
| Crowd patterns: two-way doorway queue, corner counter-flow, parallel / crossing / random flow, dense loop | Same patterns, staged where our room allows | M5 |
| Difficulty levels: crowd size, speed, number moving at once | Same | M5 |
| Camera and single-line laser scan | Splat renderer; rays against room mesh and people | M4, M5 |
| Person detection and re-identification | Same methods, tested on our images | M5 |
| Baseline followers: PID, DWA, SFM, MPC variants | PID first, then one MPC variant | M4, M5 |
| End-to-end baselines: TrackVLA, OA-VAT | Optional: need gated weights and much GPU memory | later |
| Resumable batches, tables, plots, videos | Same | M5 |
| Tool for adding scenes | Scan → frontend → map | M2 |
| Keyboard control | Same | later |
| Four different places | **One scan now.** Others need new scans | open |
| Weather and time of day | **Not possible with baked light.** Brightness and color changes only | partly |
| Wheeled and humanoid robots | Replaced by a quadruped | M6 |

**Beyond FB2:** scanned rooms, a learned pedestrian backend, a quadruped, and look-alike and occlusion tests for the owner's identity.

## Milestones

Limits marked * are proposals to confirm.

**M1. Room seen from robot height** (problem S-P6; full test in its own `[RnD]` issue)
- [ ] Render the current model along a path 0.43 m above the floor, next to mesh depth
- [ ] Decide: usable, or record the room again with a low pass
- *Done when:* floor, walls and furniture legs are usable on at least 90%* of the path. The room was filmed from 1.17 m and higher, so this is the largest risk.

**M2. Splat-Nav frontend**
- [ ] Loader for RaDe-GS, removal of stray Gaussians, height band flattened to 2D
- [ ] Routes, waypoint lookup, wall distance and direction
- [ ] Hand-made walls for glass, and a scale check against measured lengths
- *Done when:* for 100 random start and goal pairs, at least 95%* get a route, none crosses the room mesh, and scale is within 2%*.

**M3. Two pedestrian backends**
- [ ] Shared contract, integrator and log
- [ ] SFM backend from FB2, with its MIT notice
- [ ] BT backend: robot as a neighbor that does not give way, wall distance connected, trained tree loaded
- [ ] Simple baseline: walk to the waypoint, with the BT's safety filter
- *Done when:* 10 people walk for 10 minutes on every backend with no wall crossing, at most 5%* stuck, and identical results for identical seeds.

**M4. First complete following episode**
- [ ] Owner on a fixed route, simple body shapes, moving-base quadruped
- [ ] Color, depth and person masks from the splat renderer
- [ ] Follower that knows the owner's true position (PID)
- [ ] Logs in FB2's format, scored by FB2's scorer
- *Done when:* 10 of 10 episodes succeed without other people, and people and room hide each other correctly.

**M5. FB2 feature coverage**
- [ ] Crowd patterns and difficulty levels in the scenario layer
- [ ] Laser scan, detection and re-identification, one follower that uses images, one MPC follower
- [ ] Resumable batches, tables, plots and videos
- [ ] Look-alike and occlusion tests
- *Done when:* every row marked M4 or M5 in the checklist works on both backends.

**M6. Quadruped with leg physics**
- [ ] Go2 in MuJoCo on our room mesh, with a walking policy that follows speed commands
- [ ] Camera moves with the body
- *Done when:* no falls in 10 episodes, and M4 passes again with it.

**M7. Our avatars**
- [ ] Walking motion matched to speed, then Gaussian avatars for owner and pedestrians
- *Done when:* the person detector finds avatars as often as the M4 bodies, within 5 points*.

**M8. Comparison and report**
- [ ] SFM against BT with the same routes, seeds and followers
- [ ] Summary with limits and failed runs

**Order:** M1 → M2 → M3 → M4 → M5 → M8. M6 and M7 can start after M4 and do not block M8.

## Experiment (M8)

**Questions:** Does the choice of pedestrian backend change which follower is best? Does the BT behave more like real people than SFM?

| ID | Pedestrians | Why |
| :--- | :--- | :--- |
| B0 | Replayed paths that ignore the robot | What reacting adds |
| B1 | Waypoint + safety filter | What the filter does alone |
| B2 | SFM | FB2's standard |
| B3 | SFM + safety filter | Separates the model from the filter |
| B4 | BT + safety filter | Our method |

- **Follower metric (primary):** FB2 success. No collision, never more than 3 m from the owner for over 10 s, and within 3 m at the end.
- **Pedestrian metrics:** collisions, time stuck, speeds and distances against real pedestrian data.
- Ten seeds per case. Scenario, routes and speeds are the same for all five.

## Unclear points in the goal, and what this plan assumes

| Point | Why it matters | Assumed |
| :--- | :--- | :--- |
| **"All features of FB2"** | It has about 15 feature groups. Two do not fit a scan: weather, and four different places | The checklist above. M5 is the target, not M4 |
| **"Quadruped"** | A camera moving like a dog and a robot with leg physics differ greatly in effort | Moving base first (M4), leg physics later (M6) |
| **Who moves the owner?** | If the backend does, SFM and BT produce different owner paths, and follower scores cannot be compared | Fixed route, the same for both |
| **Does the crowd avoid the robot?** | Without it, collisions are partly the crowd's fault | Yes, in both backends, with the same robot size |
| **SFM against BT is not like for like** | FB2's behavior is SFM **plus** scene rules such as queues. The BT has its own safety filter | Rules move to a shared layer, and B1 and B3 isolate the filter |
| **Splat-Nav is not a crowd planner** | It handles static scenes and one robot | It supplies map and routes only |
| **What does the follower see?** | True positions and images test different things | Both, reported separately |
| **One room** | Results may not carry over | Say so. Add scans when M4 works |
| **What is the claim?** | "Same features on splats" is engineering, not yet a result | The two questions of the experiment |

## What we know already

- **Room:** about 74 m² of connected free floor, 27 × 9 m (rough estimate). Cameras were 1.17 to 1.67 m above the floor, median 1.51 m.
- **BT code:** 155 of 157 tests pass here; the other 2 need the ETH dataset. The trained trees are not on this machine.
- **BT and robot:** with a waypoint controller and the default filter, 38 to 46% of 200 simulated people came closer than 0.45 m to a robot that never
  gives way. With full avoidance effort toward the robot, none did, and all reached their goal.
- **BT results so far:** the safety filter prevents most collisions, and the tree adds little there. This is why B1 and B3 exist.
- **SFM code:** already accepts a robot, neighbors, and wall distance and direction, so it fits the shared contract.
- **Splat-Nav:** code read, not run.

## Code and data

- Shared code: `src/follow_bench/` with `frontend/`, `backends/`, `scenario/`, `robot/`, `render/` and `eval/`. Study scripts stay in this folder.
- Results: `outputs/gs_follow_bench/`. Large files: `data/gs_follow_bench/`.
- `generative_bt` also has a package named `src`, so its backend runs in its own process or is loaded by path.
- Time steps: people 0.05 s, camera and follower 0.1 s as in FB2, leg physics 0.005 s.
- Licences: FB2 and Splat-Nav are MIT, and the Go2 model is open. The flow matching library is non-commercial.
  Copy nothing from private repositories.

## Cost and approval

M1 needs minutes of GPU time. M2 and M3 need no training. Batch times are measured in M4, before asking approval for M5, M6 training or M8.
A new recording and new packages are asked for separately.

## Decisions for the user

1. Is a moving base enough for the first version, with leg physics in M6?
2. Where are the trained Flow2BT trees?
3. Can the room be recorded again at 0.4 m height if M1 fails, and can we scan more places for M5?
4. May the robot and wall changes be made in `generative_bt` itself?
