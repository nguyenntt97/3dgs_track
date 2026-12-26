# Problems: human avatar

`Open` problems have evidence in this repository. `Proposed` ones have not been measured or agreed on yet.

The evidence comes from two pilots with one seed, one test subject and 30 frames: `outputs/option1_full/` (A) and `outputs/option1_pbr_v2/` (B,
with relighting). They used different input and test cameras, so **A and B cannot be compared with each other**.

## H-P1. Cameras cannot be estimated from the images · open

- **What fails:** VGGT followed by bundle adjustment. No feature track survived in either pilot, so the adjustment did nothing.
- **Evidence:** camera position error of 30 cm (A) and 89 cm (B), rotation error of 9° and 19°.
- **Target:** to be set in the plan. For now, all other results use the dataset's cameras.

## H-P2. The avatar looks poor on a new person · open

- **What fails:** appearance and outline on held-out cameras of an unseen subject.
- **Evidence:** foreground PSNR of 14.9 dB (A) and 13.5 dB (B), mask overlap of 0.79 and 0.80.
- **Target:** to be set after a check of how much is due to misaligned body fits, blur in the model, or only five training subjects.

## H-P3. No result uses a live body pose · open

- **What is missing:** both pilots were driven by the body fits that come with the dataset. A real system has to estimate the pose.
- **Evidence:** a driver exists in `src/option1/fast_mhr_driver.py`, but neither evaluation used it. The reported frame rates leave out pose estimation.
- **Target:** quality loss and time per frame, measured with the live pose.

## H-P4. Tracking is not measured · open

- **What is missing:** only rendering is scored. Good images do not prove that a Gaussian stays on the same body point.
- **Target:** a tracking score, as in the [survey's metric list](../../survey/human_recon/realtime_zeroshot_multiview_human_4dgs_tracking.md#6-datasets--evaluation-benchmarks).

## H-P5. Several people at once · proposed

- **What is hard:** people hide each other, identities swap, and cost grows with each person.
- **Evidence:** from the literature only. Our pilots have one person.

## H-P6. The avatar is not yet an asset for simulation · proposed

- **What is missing:** a simulator needs a skeleton with joint limits, a collision shape, contact with the floor, and motion that obeys physics.
- **Evidence:** none. No study has tested this.
- **Target:** to be agreed with the user: which simulator, and whether the person is replayed or controlled.
