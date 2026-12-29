# Plan: tracking a registered person from a partly visible body

Written 2026-12-28 as a **draft**. Track: human_avatar. Problems: H-P3, H-P4, H-P7. Idea: H-I7. Approved: **steps 1 and 2 on public video, 2026-12-29**, with
the TPT-Bench 0015 and NLF downloads. Later steps: no. **Step 1 is done** ([result](results/step1_truth.md)), step 2 is next.

**Changed 2026-12-28, before any run:** distance is judged on simulated and real robot clips instead of MVHumanNet, and a constant guess (D4) is
added as a control. The reason is under [Data and metrics](#data-and-metrics). To start work, read [README.md](README.md).

**Changed 2026-12-29, before any run:** the tracker works on **video**, with a new stage G for time. Steady results over time count as much as accuracy
in single frames. The robot clips come later, so public video is used first. The user accepted non-commercial use of the NLF models.
The avatar from our earlier pilots (A5) is now the test avatar and the baseline for the avatar steps.

**Changed 2026-12-29, after step 1 and before any tracker run:** the true distance comes from the lidar instead of the depth camera. Legs-only views
are made by hiding the upper body, because only 16 test frames have them naturally. G3 is run with and without odometry. Step 2 is split into three.

## Question

A person is registered once as a deformable Gaussian avatar. Does that avatar let one low, moving camera estimate **identity, distance and pose**
better than a generic body model, when often only the legs and hips are visible? And do the results stay **steady over a whole video**, without lagging
behind the person?

**Not in scope:** relighting, several registered people, robot control, running on the robot's own computer.

## Pipeline

```mermaid
flowchart TD
    subgraph REG["Registration, once"]
        V["Clip of the person turning, with low views"] --> A["A. Avatar"]
        A --> B["B. Real size"]
        B --> REF["Person model: Gaussians, skeleton, bone lengths, seen parts"]
    end
    subgraph LIVE["Video, frame by frame, past frames only"]
        IMG["Image, person mask followed over time, camera motion"] --> C["C. Body points with uncertainty"]
        C --> D["D + G. Fit pose and distance over the last second"]
        MEM["Memory: motion, identity score, last sure state"] --> D
        D --> E["E. Render and correct"]
        E --> F["F. Identity from visible parts, added up over time"]
        F --> OUT["Pose, distance, identity: same, other or unsure"]
        OUT --> MEM
    end
    REF --> D
    REF --> E
    REF --> F
    OUT --> S["Score, then keep or drop the candidate"]
```

## Part 1: the avatar

### What tracking needs from it

| Need | Why |
| :--- | :--- |
| **Fixed link from each Gaussian to a body part** | Lets the tracker compare only the parts it sees |
| **Real size and correct bone lengths** | A 10% size error gives about a 10% distance error |
| **Good legs, hips and shoes from low angles** | That is most of the image at 1 to 2 m |
| **A "seen" flag per Gaussian** | Invented surfaces, such as an unseen back, must not count as identity evidence |
| **Plain Gaussians as output** | A neural image renderer can hide errors and is harder to fit against |
| **Fast registration** | The person should not have to wait minutes |

Image quality alone does not decide the choice.

### Candidates

| ID | Avatar | For | Against |
| :--- | :--- | :--- | :--- |
| **A1** | [LHM++](../../../../survey/human_recon/01_human_3dgs_and_body_priors/lhm.md) | No camera poses needed. The authors list 1.3 s for 8 views and 8 GB. Exports plain Gaussians. Code is Apache-2.0 | Learned guesses fill unseen parts. Real size is not given. Weights for the default model were still marked as pending |
| **A2** | [HumanGS](../../../../survey/human_recon/01_human_3dgs_and_body_priors/humangs.md) | Gaussians sit on body-mesh points, so the part link is exact. Code is public | Needs known cameras and body fits |
| **A3** | A1, then a short fit to the person's own clip | Should correct legs, shoes and size | Slower. Can bake in the clip's light and pose errors |
| **A4** | **Control:** body mesh with the person's bone lengths, no Gaussians | Shows whether Gaussians help at all | No clothing or appearance |
| **A5** | **Baseline:** our [Option 1](../option1_avatar/README.md) avatar, pilot B | Trained model and code are here. Each Gaussian is tied to a body point. Built in about 0.5 s from 8 calibrated photos | 13.5 dB and 0.80 mask overlap on an unseen person. Weak on lower clothing and shoes |

**Expected choice: A3.** A1 supplies a complete avatar and the fit makes it this person's. A4 has to lose for the Gaussians to be worth keeping.

### What the earlier pilots give us

Pilots A and B were run on MVHumanNet and tested on 30 frames of subject 100007.

- **Reuse:** the trained models, the skeleton deformation, the differentiable renderer, and the link from Gaussians to body points. The avatars were
  not saved, but can be built again from the models.
- **Use A5 first in step 5a,** to build and debug render-and-correct without waiting for LHM++. A failure with A5 alone does not reject the idea,
  because its outline is poor.
- **Known faults, seen in the saved images:** a skirt is torn or forms around two separate legs, and shoes are blurred or rough. The outline is
  shifted against the photo. These are the parts a low camera sees most.
- **Never tested:** a body pose estimated from the images, steadiness over time (the 30 frames were spread out), and a score for hips to feet.
- **Not evidence:** pilot B separates clothing color from light, but that was never scored.
- **Test subject:** 100007 has already been looked at in both pilots. It stays out of training and tuning, but is no longer a fully unseen test.

### How it deforms

1. **Skeleton:** the body pose moves every Gaussian. Always on.
2. **Cloth offset, learned at registration** (part of A3): a small correction that depends on the pose.
3. **Live cloth offset** (E4): sparse control nodes, on visible parts only, limited in size and never saved into the avatar.

Live images never change bone lengths or colors. Otherwise the avatar could slowly turn into another person.

### Registration clip

One slow turn, once standing and once walking, partly filmed from robot height. Size comes from a depth camera (**B1**) or a measured body height
(**B2**).

## Part 2: the partial-body tracker

One module estimates the three outputs together, because they depend on each other.

### C. Body points

| ID | Method | For | Against |
| :--- | :--- | :--- | :--- |
| **C1** | [NLF](https://arxiv.org/abs/2407.07532) | Returns any chosen body point **with an uncertainty**, also outside the image. 79 frames per second on an RTX 3090 (authors) | Models are for non-commercial research only |
| **C2** | [SAM 3D Body](https://arxiv.org/abs/2602.15989), fast version | Best published evidence for this case: joint error of 49 mm with the upper body cut off, 35 mm for average views | About 65 ms per frame on an RTX 5090 (authors). Uncertainty output to be checked |

Ask for a few hundred points that are tied to the avatar. A point outside the image or behind something gets no weight from the image.

### D. Pose and distance

Solve for the root position $t$ and pose $\theta$, with the bone lengths $\beta$ **fixed** from registration:

$$\min_{\theta,\,t}\ \sum_k w_k\,\lVert \pi(X_k(\theta,\beta)+t) - u_k\rVert^2 + E_\text{motion} + E_\text{pose prior}$$

$u_k$ is the point found in the image and $w_k$ falls with its uncertainty. Joints that are not visible follow the motion and pose terms, and are
**reported as guessed**. The fit also gives an uncertainty for the distance.

| ID | Distance from | Role |
| :--- | :--- | :--- |
| **D3** | Generic body size | Control |
| **D4** | One constant distance, the median of the development clips | Control: shows whether the test has enough variation |
| **D1** | Registered bone lengths | Main idea |
| **D2** | D1 and foot contact with the floor, using camera height and tilt | Works without knowing who it is, when a foot is visible |

**The main trap:** with fixed bone lengths, a shorter stranger looks like the registered person standing farther away. D1 alone therefore cannot
say who it is. The floor distance does not use body size, so **a gap between the two distances is evidence of another person**.

### G. Time

Frame-by-frame results shake. In [one published comparison](https://arxiv.org/abs/2611.09195) on EMDB, NLF-S has a jitter of 100 where the true motion
has 9.5 (10 m/s³). A simple filter lowers it to 31, but strong filtering of the authors' own model also made its pose slightly worse.

| ID | Method | Role |
| :--- | :--- | :--- |
| **G1** | Each frame alone | Control |
| **G2** | G1, then a causal filter (1 Euro) on pose and position | Cheap baseline. Can lag |
| **G3** | **Fit the last second together** (about 30 frames) with one fixed set of bone lengths | Main idea |
| **G4** | [OnlineHMR](https://arxiv.org/abs/2603.17355), a causal video model | Outside baseline. 3.3 frames per second (authors) |
| **G5** | G3 with a learned motion prior | Only if G3 fails on hidden legs. [MoPO](https://arxiv.org/abs/2605.09856) is one example |

G3 minimizes over the window $W$:

$$\sum_{i\in W}\sum_k w_{ik}\,\lVert \pi(X_k(\theta_i,\beta)+t_i) - u_{ik}\rVert^2 + \lambda_a\sum_i\lVert \ddot{t}_i\rVert^2 + \lambda_\theta\sum_i\lVert \ddot{\theta}_i\rVert^2 + \lambda_f\,E_\text{foot}$$

- **Smooth in the world, not in the image.** Robot odometry removes the camera's own motion first. Otherwise each step of the robot looks like a
  movement of the person.
- **$E_\text{foot}$:** a foot on the ground does not slide. This steadies distance as well as pose.
- **A leg hidden for a moment** is carried by the frames before it, with growing uncertainty.
- **Past frames only.** A version that waits a few frames may be reported, but is not the main result.
- **Identity adds up:** each frame adds a little evidence, frames close together count less because they are alike, and old evidence fades. One bad
  frame cannot change the answer.
- **After a loss** the window is cleared. The old motion must not pull the new person into the old track.
- **Person mask:** followed through the video by a tracker with memory. A mask that jumps to someone else is a main cause of errors, so the identity
  stage can reject it.

### E. Render and correct

| ID | Compare | Note |
| :--- | :--- | :--- |
| **E1** | Nothing | Control |
| **E2** | Outline and body parts | Little affected by light |
| **E3** | E2 and color | Expected to fail when the light changes; tested to confirm |
| **E4** | E2 and live cloth offset | Only if E2 leaves errors on clothing |

[HumanSplatHMR](https://arxiv.org/abs/2605.02784) corrects pose this way but learns the avatar at the same time.
[ODHSR](https://arxiv.org/abs/2504.13167) reports more jitter where body parts are not visible, so E changes only visible joints. Its result goes back
into the window of G3, and cloth offsets (E4) may change only slowly from frame to frame.

### F. Identity

Each cue gives a score for "same person" against "other person", and only visible parts count.

| Cue | Strong when | Weak when |
| :--- | :--- | :--- |
| **Motion:** is this where the person could be now? | Tracking was not interrupted | After a long loss |
| **Size:** bone proportions, and the gap between the two distances | Hips to feet are visible | Similar build, bent legs, no foot visible |
| **Appearance:** learned features per body part, compared with the same part of the avatar | Light is similar, clothes differ | Dark, or similar clothes |

| ID | Cues |
| :--- | :--- |
| **F1** | Motion and fit quality |
| **F2** | F1 and appearance |
| **F3** | F1 and size |
| **F4** | F1, appearance and size |

- **Three answers:** same, other, unsure. Few visible parts or cues that disagree give *unsure*, and the last state is carried forward.
- **Fixed limits:** the thresholds are set on development people and then frozen.
- **Outside baseline:** [OCL-RPF](https://arxiv.org/abs/2309.11727), which learns the person's part features while following.

## Data and metrics

| Data | Used for | Limits |
| :--- | :--- | :--- |
| [**TPT-Bench**](../../../../survey/human_recon/datasets/tpt_bench.md), sequence 0015 | **First.** Distance, steadiness and identity in a crowd. The color camera is 44 cm above the floor and tilted up by 10° (measured), with color, depth and odometry at 30 Hz and lidar at 10 Hz. 202 s, 28 disappearances | One person, one sequence, mostly dark at close range. No body pose. 11 GB |
| [**EMDB**](https://eth-ait.github.io/emdb) | Pose, distance and steadiness against sensors. 58 minutes, 10 people, moving camera | Hand-held, so not robot height; use legs-only crops. The user has to apply for access |
| **Our own robot clips**, simulated and real | Final check on the real task | Later |
| **MVHumanNet**, seven subjects | Checking code and leg pose in single frames, and avatars. 100001 to 100006 development, 100007 test | **Not usable for time:** see below |

Measured on MVHumanNet, and why it cannot judge distance or time:

| Fact | Consequence |
| :--- | :--- |
| Image numbers go up in steps of 5, and people stay within 0.9 m | Too few frames and no walking, so it cannot test motion |
| Cameras are 1.1 to 2.1 m above the feet | No view from robot height |
| 90% of views have the pelvis 1.97 to 2.45 m away | A constant 2.17 m is wrong by only 12 cm (median) |
| Leg length differs by 2.5% on average from the mean of the others | Perfect bone lengths could gain only about 5 cm |
| Leg lengths nearly match in 100001/100002 and 100005/100006 | Possibly the same person in other clothes. Check before using them as strangers |

- **Truth:** distance from the lidar on TPT-Bench, otherwise from the simulator, calibrated cameras or depth. It is the distance to the front of the
  body at hip height. Depth is never an input when it is also the truth. Pose from the dataset's body fits, which are estimates themselves.

| Output | Metric |
| :--- | :--- |
| **Distance (primary)** | Median absolute error in cm at 1 to 3 m, with everything above 1.0 m hidden. The full view is reported next to it |
| **Steadiness (primary, next to distance)** | Acceleration error of visible joints and of the position. Jitter is reported next to that of the true motion |
| **Lag (guard)** | Time shift that best lines up the result with the truth. At most one frame* |
| **Pose** | Error of visible joints. Guessed joints are reported separately |
| **Foot sliding** | Movement of a foot while it is on the ground |
| **Over the whole video** | Identity switches, longest unbroken track, and frames needed to recover after a loss |
| **Identity (guard)** | False accepts, false rejects and the share of *unsure* |
| **Uncertainty** | How often the true distance lies inside the stated 90% range |
| **Avatar** | Mask overlap and foreground PSNR, LPIPS and SSIM, with a separate score for hips to feet |
| **Cost** | Time per frame with every stage counted, peak memory |

**Adopt if** one of the two primary metrics improves under the rule in [evaluation.md](../../../../memory/evaluation.md), the other does not get worse,
and neither lag nor false accepts rise. **Low jitter alone is no success:** a frozen result has none. Intervals are computed over blocks of video,
because neighboring frames are not independent. Change one stage at a time. At the
end, remove each winner once.

## Steps

Limits marked * are proposals to confirm.

| # | Deliverable | Stop and report if |
| :--- | :--- | :--- |
| 1 | **Done.** TPT-Bench 0015 read, clocks and lidar position corrected, true distance, frame list, one scorer. [Result](results/step1_truth.md) | Distance on the person missing in more than half of the frames*. It was 11% |
| 2a | C1 on a few seconds of dev video: is the person found in dark and cut-off views, are the uncertainties useful, time per frame | The person is found in less than half of the dev frames at 1 to 3 m* |
| 2b | G1, G2 and G3 with the generic body (D3) on the dev blocks, full view and legs only. G3 with and without odometry. Then fix all settings | G3 is not steadier than G2 at the same lag and distance error |
| 2c | The fixed settings once on the test blocks. C2 as a check on part of it, after its download is approved. Pose on EMDB once access is granted | – |
| 3 | D3, D4, D1, D2 with the winner of step 2. Bone lengths come from 120 to 130 s, which is in neither dev nor test | D1 does not beat both D3 and D4 by 30%*. The person model then does not help distance |
| 4a | Score A5 again with a hips-to-feet score and a fixed camera list. No training | – |
| 4b | A1, A2 and A3 against A5 and A4, on one development person, then on the others | None beats A5 on hips to feet. Then keep A5 or drop Gaussians |
| 5a | Build E1 and E2 with A5 and A4 on MVHumanNet, starting from poses with a known error added | E2 cannot undo a small known error. Then the fitting code is wrong |
| 5b | E1 to E3 on video with the winner of 4b, then E4 if needed | E2 does not improve on E1, or no Gaussian avatar beats A4. Then drop rendering from the live loop |
| 6 | F1 to F4 and OCL-RPF, over whole videos | F4 accepts more strangers than F1 |
| 7 | Our own robot clips, then the frozen pipeline on new recordings | – |
| 8 | `outputs/owner_model_tracking/summary.md` | – |

**Steps 1 to 3 come first on purpose.** They need no avatar and no training, and they can prove the main idea wrong.

## Cost

- **Step 1:** about one minute on the CPU.
- **Steps 2 and 3:** inference only. Step 2a gives the time.
- **Disk:** 11 GB for the TPT-Bench recording, as much again to unpack it, and 6.2 GB of extracted frames. NLF: 0.3 GB (S) and 0.5 GB (L).
- **Step 4a and 5a:** inference and small fits with models we have.
- **A3:** one short fit per person. Time unknown until the first one.
- **Downloads:** TPT-Bench 0015 and NLF are approved. SAM 3D Body, LHM++ and the SMPL-X body models still need approval.

## Risks

| Risk | Handling |
| :--- | :--- |
| Simulated clips lack real blur and light | Report simulated and real clips in separate tables |
| A bent or foreshortened leg makes size ambiguous | Use all visible bones, the distance uncertainty and several frames |
| No foot visible, so no floor distance | Use D1 alone, and give the size cue no weight |
| Smoothing hides errors and reacts late when the person turns or stops | Lag is a guard metric. Turns and stops are scored apart |
| Wrong odometry shakes the whole result | Score with and without it. On TPT-Bench it differs from lidar matching by 6.6 cm over one second (median) |
| A5 was trained on subjects 100001 to 100005, so it looks better on them | Compare avatars on 100006, and report 100001 to 100005 apart |
| Close views are nearly all dark on TPT-Bench | Dark and bright frames are reported apart. A failure there may be about light, not about the method |
| Only one public sequence | Call it a pilot. More sequences have to be requested or recorded |
| Camera tilt changes while a legged robot walks | Take tilt per frame from the motion sensor. Report distance error against tilt error |
| Two people of similar build and clothing | Expect *unsure*. This plan does not claim to solve it |
| Licenses | NLF models are non-commercial. SAM 3D Body and SMPL-X terms are read before download |

## Decisions for the user

1. ~~Non-commercial use of the NLF models~~: accepted 2026-12-29.
2. Are the limits marked * right?
3. Apply for EMDB access?
