# Problems: static scene

`Open` problems have evidence in this repository. `Proposed` ones have not been measured or agreed on yet.

## S-P1. Camera times are wrong · solved for one recording

- **What fails:** the GoPro file repeats every second frame, so half of the extracted frames carry a late time, and its clock is offset from the Quest.
- **Evidence:** correcting the repeats cuts the held-out GoPro error from 1.46 to 0.90 px.
- **Target:** offset error at most 1 ms on injected errors. Reached (0.80 ms).
- **Left to do:** confirm on a second recording.

## S-P2. Camera poses and starting points limit quality · open

- **What fails:** the Quest solve ignores rolling shutter and lets the headset path drift only slowly.
- **Evidence:** in one stretch (169–175 s) the Quest-only render is sharp but shifted by about 1.0 px.
- **Target:** a gain on held-out Quest views that passes the adoption rule.

## S-P3. Adding the GoPro makes Quest views worse · open

- **What fails:** training on both devices scores below Quest alone on evenly spaced Quest views.
- **Evidence:** 27.96 against 28.83 dB, three seeds. Fewer training visits explain part of it. Blur and Quest poses are not the main cause.
- **Target:** with the GoPro, Quest views at least as good as Quest alone, while keeping the gain in the 2-second gaps.

## S-P4. Glass, reflections, screens and far areas fail · open

- **What fails:** rooms behind glass turn to fog, bright windows vanish, video screens blend together.
- **Evidence:** the quality report. Quest-only has nearly as many bad patches (4.7% against 5.0%), so the scene is the cause.
- **Target:** to be set. These areas need their own score, because the average image score hides them.

## S-P5. The result is not yet an asset for simulation · proposed

- **What is missing:** a simulator needs a surface to collide with, a checked metric scale, and separate objects. We only score images and relative depth.
- **Evidence:** none. No study has tested this.
- **Target:** to be agreed with the user: which simulator, which task, and what error is acceptable.

## S-P6. The room may look wrong from robot height · proposed

- **What may fail:** a quadruped's camera sits at about 0.43 m. Undersides and low sides of furniture may be missing, and floaters may show.
- **Evidence for our room:** indirect. The recording cameras were 1.17 to 1.67 m above the floor. No render from 0.43 m has been made yet.
- **Evidence from four public rooms (provisional):** low views are 5.4 to 6.9 dB worse than head-height views. 78 to 90% of that error is on surfaces the training photos
  saw well. Of the error on those surfaces, 19 to 48% is where Gaussians float in front of them ([results](studies/robot_height_views/results/summary.md)).
- **Target:** to be confirmed: at least 90% of pixels at 0.43 m were seen in the recording and look close to a 1.5 m control.
