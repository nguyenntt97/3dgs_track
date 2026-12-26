# DMap vs GGPT

**Question.** For unposed multi-view images (4 to 16 views), which gives better cameras and dense points, and at what cost:
[DMap](https://dmap.observer/) (dense matching + dense bundle adjustment) or [GGPT](https://arxiv.org/abs/2603.11174)
(dense matching + sparse bundle adjustment + a point transformer that corrects VGGT)? Neither paper reports a comparison
with the other.

## Arms

| Arm | Pipeline | Why it is here |
|---|---|---|
| `vggt` | VGGT-1B point head | GGPT's input |
| `omega` | VGGT-Omega | DMap's input |
| `ggpt_sfm` | VGGT-1B → RoMa v2 → sparse BA → triangulation | GGPT's geometry before its network |
| `ggpt` | `ggpt_sfm` → point transformer | GGPT as published |
| `dmap` | VGGT-Omega → DMap matcher → dense BA → fused depth | DMap as published (`eth3d_hr.yaml` + dense stage) |
| `dmap_ggpt` | DMap's points as the anchor of GGPT's network, on the same VGGT-1B points | does GGPT's network add anything to DMap? |

The two methods start from different networks, and VGGT-Omega is the stronger one. So `dmap` vs `ggpt` compares the
complete systems, not the two ideas. Read each method's gain over its own input (`ggpt` − `vggt`, `dmap` − `omega`) as well.
`dmap_ggpt` vs `ggpt` swaps only the anchor geometry.

## Data and scoring

GGPT's own evaluation set (`YutongGoose/GGPT_eval`): ETH3D, Tanks and Temples, ScanNet++ at 4/8/16 views, 4D-DRESS (people),
MV-dVRK (surgery). 299 sequences. All views of a sequence share one camera with a centred principal point, and both methods are
told so. Neither gets poses or intrinsics.

`score.py` scores every arm in the same way, on GGPT's 518 px grid:

- **Points:** GGPT's protocol. Robust similarity alignment, then `auc@T`, the recall averaged over 1..T cm. Pixels without a
  prediction count as misses. `auc_valid@T` looks only at predicted pixels.
- **Cameras:** `pose_auc@T`, from the larger of the rotation and translation-direction errors of each view pair, and field-of-view error.
- **Cost:** seconds per sequence without image decoding or model loading, and peak GPU memory allocated by PyTorch.

Check on the GGPT setup: its paper lists AUC@5/10 for VGGT + GGPT with RoMa v2 on ETH3D as 54/66, 57/69, 62/75 at 4/8/16
views, and for VGGT 27/41, 23/36, 19/32. A full run should land close to these.

## Known limits

- **ScanNet++ is secondary.** Both methods trained on ScanNet++, and the scene names in the evaluation set are hashed, so an
  overlap with DMap's training scenes cannot be ruled out.
- **GGPT gets help from the ground truth on two datasets.** Its released loader crops Tanks and Temples to the ground-truth
  bounding box and 4D-DRESS to the ground-truth person mask. It is kept, because it is part of the published numbers. It
  affects `ggpt` and `dmap_ggpt`, not `dmap` or `ggpt_sfm`.
- MV-dVRK: 0.01 data units are scored as "1 cm" by GGPT's code and reported as 1 mm in its paper. The tables here use the same scale.
- GGPT's triangulation runs in chunks of 10,000 tracks instead of 500,000 (cuSOLVER bug on torch 2.10). Each track is solved
  on its own, so the points do not depend on it.
- DMap's time includes writing its dense output files.
- Everything here is static. Neither method models motion.

## Run

```bash
cd experiments/static_scene/studies/dmap_vs_ggpt
./run_all.sh                       # everything; restartable, skips finished sequences
TAG=_pilot ./run_all.sh --limit 3  # 3 sequences per dataset
```

Give the GPU to the run alone, otherwise the times are not comparable. A pilot's sequences are reused by the full run.
The pilot (33 sequences) took 17 minutes and 7 GB; scaled up, the full run needs about 2 to 2.5 hours and 65 GB on the data drive.

- Tables and logs: `outputs/dmap_vs_ggpt/` (`summary.md`, `summary.csv`, `per_sequence.csv`, `logs/`)
- Code checkouts, weights, evaluation data, predictions: `data/dmap_vs_ggpt/` (data drive)
- Environments: `dmap` (Python 3.12, torch 2.14.1, Triton 3.8.0) and the existing `ggpt`
- Versions: DMap `cb01250`, GGPT `7e5fbdc`. `code/ggpt` is a clean checkout; `~/projects/GGPT` has local edits (among them a
  stray backtick in `benchmark_sfm.yaml`) and is used only for its weights and the installed RoMa v2 and Pointcept packages.
- DMap's weights and VGGT-Omega are for noncommercial use only.
