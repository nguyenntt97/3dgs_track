# Plan: Option 1 avatar on an unseen person

Written 2026-12-25 as a **draft**. Track: human_avatar. Problems: H-P1, H-P2, H-P3, H-P4. Ideas: H-I1 to H-I4. Approved: **no**.

## Question

Does the live correction improve both the image and the tracking on unseen people, and does that hold when cameras and body pose are estimated
instead of taken from the dataset?

**Not in scope:** several people, relighting quality, export to a simulator.

## Variants

| ID | Cameras | Body pose | Correction |
| :--- | :--- | :--- | :--- |
| Base | dataset | dataset | off |
| A | dataset | dataset | on |
| B | estimated | dataset | on |
| C | dataset | live | on |
| D | estimated | live | on |

Base against A tests the idea. A against B and C shows what each estimate costs. D is the real system.

## Data and metrics

- **Data:** MVHumanNet. Keep 100006 for validation and 100007 for test. One test subject is too few for a claim, so more are needed before step 3.
- **Cameras:** one fixed list of input and test cameras, saved as a JSON file in this folder.
- **Primary metric:** foreground PSNR on held-out cameras of unseen subjects.
- **Also reported:** box SSIM and LPIPS, mask overlap, tracking error, time per frame with every stage counted, peak memory.
- **Adopt if:** the rule in [evaluation.md](../../../../memory/evaluation.md) holds.

## Steps

| # | Deliverable | Stop and report if |
| :--- | :--- | :--- |
| 1 | Camera list, one scorer with a tracking score, both pilot models scored again on the same cameras | The body fits do not line up with the images; then fix that first |
| 2 | Camera estimation on single frames: SIFT, RoMa v2, DMap | No method gives usable cameras; then B and D are dropped |
| 3 | Base and A, three seeds | A does not pass the adoption rule |
| 4 | Live pose, scored against the dataset's body fits | It cannot run within the time limit per frame |
| 5 | B, C and D with the models of step 3 | – |
| 6 | `outputs/option1_avatar/summary.md` | – |

Steps 1, 2 and 4 need no training.

## Cost

Training: three runs if one model serves both Base and A, about 20 minutes each at pilot B's speed (12 epochs × 92 s). More training
subjects raise this. Scoring, step 2 and step 4 have not been timed.

## Risks

| Risk | Handling |
| :--- | :--- |
| Five training subjects are too few for unseen people | Compare error on training and test subjects before changing the model |
| The dataset's body fits serve as truth for pose and tracking, but are fits themselves | Check them against the images in step 1 and state the error |
| The tracking score rewards the rig, since both use the same body model | Add image-based point tracks on clothing |
