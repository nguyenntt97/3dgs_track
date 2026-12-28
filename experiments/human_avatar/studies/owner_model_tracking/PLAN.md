# Plan: tracking a registered person from a partly visible body

Written 2026-12-28 as a **draft**. Track: human_avatar. Problems: H-P3, H-P4, H-P7. Idea: H-I7. Approved: **no**.

**Changed 2026-12-28, before any run:** distance is judged on simulated and real robot clips instead of MVHumanNet, and a constant guess (D4) is
added as a control. The reason is under [Data and metrics](#data-and-metrics). To start work, read [README.md](README.md).

## Question

A person is registered once as a deformable Gaussian avatar. Does that avatar let one low, moving camera estimate **identity, distance and pose**
better than a generic body model, when often only the legs and hips are visible?

**Not in scope:** relighting, several registered people, robot control, running on the robot's own computer.

## Pipeline

```mermaid
flowchart TD
    subgraph REG["Registration, once"]
        V["Clip of the person turning, with low views"] --> A["A. Avatar"]
        A --> B["B. Real size"]
        B --> REF["Person model: Gaussians, skeleton, bone lengths, seen parts"]
    end
    subgraph LIVE["Every frame"]
        IMG["Image, person mask, camera height and tilt"] --> C["C. Body points with uncertainty"]
        C --> D["D. Pose and distance fit"]
        PREV["Last state and motion"] --> D
        D --> E["E. Render and correct"]
        E --> F["F. Identity from visible parts"]
        F --> OUT["Pose, distance, identity: same, other or unsure"]
        OUT --> PREV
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
| **A5** | Our [Option 1](../option1_avatar/README.md) avatar | Code is here | 13.5 to 14.9 dB on an unseen person |

**Expected choice: A3.** A1 supplies a complete avatar and the fit makes it this person's. A4 has to lose for the Gaussians to be worth keeping.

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

### E. Render and correct

| ID | Compare | Note |
| :--- | :--- | :--- |
| **E1** | Nothing | Control |
| **E2** | Outline and body parts | Little affected by light |
| **E3** | E2 and color | Expected to fail when the light changes; tested to confirm |
| **E4** | E2 and live cloth offset | Only if E2 leaves errors on clothing |

[HumanSplatHMR](https://arxiv.org/abs/2605.02784) corrects pose this way but learns the avatar at the same time.
[ODHSR](https://arxiv.org/abs/2504.13167) reports more jitter where body parts are not visible, so E changes only visible joints.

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

- **Simulated robot clips** with true positions, and **our own robot recordings** with depth. Distance and identity are judged here. The user
  selects the clips.
- **MVHumanNet, seven subjects:** only for checking code and leg pose, on images cropped to legs only, hips down, one side and full body.
  Subjects 100001 to 100006 are for development and 100007 for test.

Measured on MVHumanNet, and why it cannot judge distance:

| Fact | Consequence |
| :--- | :--- |
| Cameras are 1.1 to 2.1 m above the feet | No view from robot height |
| 90% of views have the pelvis 1.97 to 2.45 m away | A constant 2.17 m is wrong by only 12 cm (median) |
| Leg length differs by 2.5% on average from the mean of the others | Perfect bone lengths could gain only about 5 cm |
| Leg lengths nearly match in 100001/100002 and 100005/100006 | Possibly the same person in other clothes. Check before using them as strangers |

- **Truth:** distance from the simulator, calibrated cameras or depth. Depth is never an input when it is also the truth. Pose from the dataset's body fits, which are estimates themselves.

| Output | Metric |
| :--- | :--- |
| **Distance (primary)** | Median absolute error in cm at 1 to 3 m, legs-only crops |
| **Pose** | Error of visible joints. Guessed joints are reported separately |
| **Identity (guard)** | False accepts, false rejects and the share of *unsure* |
| **Uncertainty** | How often the true distance lies inside the stated 90% range |
| **Avatar** | Mask overlap and foreground PSNR, LPIPS and SSIM, with a separate score for hips to feet |
| **Cost** | Time per frame with every stage counted, peak memory |

**Adopt if** the rule in [evaluation.md](../../../../memory/evaluation.md) holds and false accepts do not rise. Change one stage at a time. At the
end, remove each winner once.

## Steps

Limits marked * are proposals to confirm.

| # | Deliverable | Stop and report if |
| :--- | :--- | :--- |
| 1 | Inspect one simulated and one real clip: true distance, camera height and tilt. Frame list and one scorer | Neither has a usable true distance |
| 2 | C1 against C2 on MVHumanNet crops and the clips of step 1 | Neither keeps visible-joint error under 8 cm* when only legs are visible |
| 3 | D3, D4, D1, D2 on the clips. Bone lengths come from the simulated body or a separate full-body clip, never from test frames | D1 does not beat both D3 and D4 by 30%*. The person model then does not help distance |
| 4 | A1, A2, A3 against A4 on one development person, then on the others | No Gaussian avatar beats A4 in step 5 |
| 5 | E1 to E3, then E4 if needed | E2 does not improve on E1. Then drop rendering from the live loop |
| 6 | F1 to F4 and OCL-RPF | F4 accepts more strangers than F1 |
| 7 | Frozen pipeline on new recordings that were not used in development | – |
| 8 | `outputs/owner_model_tracking/summary.md` | – |

**Steps 1 to 3 come first on purpose.** They need no avatar and no training, and they can prove the main idea wrong.

## Cost

- **Steps 1 to 3:** inference only. Not timed yet.
- **A3:** one short fit per person. Time unknown until the first one.
- **Downloads that need approval:** weights for NLF, SAM 3D Body and LHM++, and the SMPL-X body models. None was found locally.

## Risks

| Risk | Handling |
| :--- | :--- |
| Simulated clips lack real blur and light | Report simulated and real clips in separate tables |
| A bent or foreshortened leg makes size ambiguous | Use all visible bones, the distance uncertainty and several frames |
| No foot visible, so no floor distance | Use D1 alone, and give the size cue no weight |
| Camera tilt changes while a legged robot walks | Take tilt per frame from the motion sensor. Report distance error against tilt error |
| Two people of similar build and clothing | Expect *unsure*. This plan does not claim to solve it |
| Licenses | NLF models are non-commercial. SAM 3D Body and SMPL-X terms are read before download |

## Decisions for the user

1. Is non-commercial use of the NLF models acceptable?
2. Which robot recordings may be used, and do they include depth?
3. Are the limits marked * right?
