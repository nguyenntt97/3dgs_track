# Compute, data and git rules

## Ask the user first

- Any training or other long GPU job. Give the number of runs, the time and the disk space.
- Downloading a dataset or model weights. Check the license first.
- Deleting or overwriting results, datasets or models.
- Commits and pushes.

Approval covers the plan as described. A larger plan needs a new yes.

## GPU

- There is one GPU and it is shared. Check `nvidia-smi` before starting.
- Never stop a job you did not start.
- Timing comparisons need the GPU to themselves. If it was shared, do not report the times as a result.

## Disk

- Large files go under `data/`, a link to the data drive. The root disk is much fuller.
- `data/` and `outputs/` are ignored by git. Anything that must survive, such as a split file, a config or a conclusion, goes in `experiments/`.
- `data/input/` and `data/processed/` are read-only for studies. Write new versions under `data/<study>/`.

## Environments

Under `/media/nguyen/conda/envs/`. Call the interpreter by its full path in scripts.

| Environment | Used for |
| :--- | :--- |
| `radegs` | Bundle adjustment, RaDe-GS training, image scores. No pandas |
| `dn-splatter` | Tables, plots, Quest depth export |
| `ggpt`, `dmap` | The methods of the same name |
| `deepba` | DeepBA reproduction |

## Working next to others

- Another person or agent may be using the same checkout. Check `git status` first, and leave changes you did not make alone.
- `third_party/` holds other people's code. Prefer a wrapper in the study to an edit there.
- Keep access tokens and personal details out of files, logs and requests to outside services.
