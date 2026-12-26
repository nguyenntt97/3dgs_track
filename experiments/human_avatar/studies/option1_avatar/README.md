# Option 1 avatar

A canonical Gaussian avatar on a body mesh. The mesh moves it, and a small network corrects it from the live images.
Next steps: [PLAN.md](PLAN.md). The code is in [src/option1/](../../../../src/option1/), because it is a pipeline and not a one-off script.

## Earlier pilots

One seed, trained on subjects 100001–100005, tested on subject 100007 with 30 frames and four held-out cameras. Cameras and body
meshes come from the dataset.

| Pilot | Correction | Foreground PSNR | Box SSIM | Mask overlap | Frames per second |
| :--- | :--- | :---: | :---: | :---: | :---: |
| A, `outputs/option1_full/` | on | 14.92 dB | 0.629 | 0.786 | 59 |
| | off | 14.78 dB | 0.545 | 0.738 | 320 |
| B, `outputs/option1_pbr_v2/`, with relighting | on | 13.51 dB | 0.631 | 0.800 | 32 |
| | off | 10.71 dB | 0.583 | 0.795 | 197 |

- Compare rows only within a pilot. A and B used different input and test cameras.
- The correction helps in both pilots, on one subject and one seed.
- The frame rate covers one rendered view, and leaves out body pose estimation and image loading.

## Run

```bash
python src/train_option1.py --out-dir outputs/option1_avatar/<run>
python src/infer_option1.py --ckpt outputs/option1_avatar/<run>/best.pt --out-dir outputs/option1_avatar/<run>
```

Always pass `--out-dir`: the default overwrites pilot B. Add `--use-vggt-ba` to test camera estimation. The environment used for the
pilots is not recorded; write it here at the next run. In pilot B, an epoch took about 92 s and the default is 12 epochs.
