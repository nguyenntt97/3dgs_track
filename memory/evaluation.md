# Evaluation rules

## Both tracks

- **Decide first.** Metrics, test data and the adoption rule are in `PLAN.md` before the first run.
- **Keep test data out.** Held-out data enters no training, no solve and no tuning. If a step did see it, say so in the report.
- **One scorer for every variant,** with the same test images, resolution and masks. Scores from different test sets are not compared.
- **Change one thing at a time.** A combined variant comes after its parts.
- **Add a control** when a variant also changes the amount of data or training. Example: dropping blurred images needs a run that drops as many at random.
- **Three seeds** (0, 1, 2) for any claim that involves training. One seed is a pilot and is labelled so.
- **Adopt a change** only if it improves the primary metric by more than twice the seed-to-seed spread, its 95% interval excludes zero,
  and no other camera or subject gets worse by more than that spread.
- **Report failures and limits,** including runs that crashed or were stopped. Separate what was measured from what is a guess.

## Static scenes

- Hold out whole moments: if one camera's image is held out, every camera's image at that moment is.
- Use an evenly spaced split and a harder split of 2-second blocks.
- Score renders at the predicted pose and again after fitting only that pose. The first includes pose error, the second mostly removes it.
- For `oic_5f_ais` seq1, use the existing `split_oic_5f_ais_seq1.json` in `studies/preprocessing_benchmark/`. Do not make a new one.

## Human avatars

- Hold out subjects as well as cameras. A subject used to pick a checkpoint is validation, not test.
- Fix the input and test cameras in the plan and use them for every variant.
- Score the person, not the empty background: report foreground or bounding-box PSNR, SSIM, LPIPS and mask overlap. Full-image PSNR alone is not enough.
- Score tracking as well as rendering.
- State where the body pose comes from. Results with the dataset's body fits and results with a live pose estimate go in separate tables.
- Report time per frame and peak GPU memory, and what the time includes.
