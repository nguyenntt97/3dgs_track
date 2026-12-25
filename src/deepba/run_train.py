#!/usr/bin/env python
"""Train DeepBA on CO3Dv2 and score it on both test sets, with progress bars.

  conda activate deepba
  python src/deepba/run_train.py                 # 10k steps, then evaluation
  python src/deepba/run_train.py --steps 50000 --anneal linear --warmup 2500
  python src/deepba/run_train.py --eval-only     # only score the last checkpoint (repeat --steps/--anneal/--out of the run)

Run the same command again to resume from the last checkpoint (saved every 500 steps).
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV_PY = Path("/media/nguyen/conda/envs/deepba/bin/python")      # used even if another env comes first on PATH
PY = str(ENV_PY) if ENV_PY.exists() else sys.executable

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--anneal", choices=["cos", "linear"], default="cos", help="learning-rate decay after warmup")
    ap.add_argument("--warmup", type=int, default=500, help="steps of linear warmup")
    ap.add_argument("--noise", type=float, default=0.05, help="std of the initial state noise (GUESS)")
    ap.add_argument("--eq11", choices=["rotated", "literal"], default="rotated", help="relative-pose averaging (GUESS: rotated)")
    ap.add_argument("--epi", choices=["aspect", "literal"], default="aspect", help="epipolar feature units (GUESS: aspect)")
    ap.add_argument("--loss-reduce", choices=["mean", "sum"], default="mean", help="over the 24 supervised iterations; Eq. 17 sums")
    ap.add_argument("--name", default=None, help="wandb run name (default: the output folder name, e.g. co3d_10000_eq11literal)")
    ap.add_argument("--splits", default="test_w35,test", help="test sets scored after training")
    ap.add_argument("--out", type=Path, default=None, help="default: data/deepba_runs/co3d_<steps> plus the non-default options, e.g. co3d_10000_eq11literal")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="compile training iterations with torch.compile")
    ap.add_argument("--wandb", choices=["online", "offline", "off"], default="online", help="Weights & Biases logging (project deepba-co3d)")
    a = ap.parse_args()
    tag = "".join(f"_{v}" for v in (a.anneal if a.anneal != "cos" else "", f"noise{a.noise:g}" if a.noise != 0.05 else "",
                                    f"eq11{a.eq11}" if a.eq11 != "rotated" else "", f"epi{a.epi}" if a.epi != "aspect" else "",
                                    f"loss{a.loss_reduce}" if a.loss_reduce != "mean" else "") if v)
    out = (a.out or ROOT / f"data/deepba_runs/co3d_{a.steps}{tag}").resolve()      # e.g. co3d_10000_eq11literal
    print("python:", PY, "\noutput:", out, flush=True)
    try:
        if not a.eval_only:
            subprocess.run([PY, "train.py", "--steps", str(a.steps), "--batch", str(a.batch), "--anneal", a.anneal, "--warmup", str(a.warmup), "--noise", str(a.noise), "--eq11", a.eq11, "--epi", a.epi, "--loss-reduce", a.loss_reduce, *(["--name", a.name] if a.name else []), "--resume", "--out", str(out), "--wandb", a.wandb, "--compile" if a.compile else "--no-compile"], cwd=HERE, check=True)
        notes = {"test_w35": "35 % window: compare this one with the paper", "test": "whole video: harder than the paper's setting"}
        for split, note in ((s, notes.get(s, "")) for s in a.splits.split(",") if s):
            print(f"\n=== {split} ({note})", flush=True)
            subprocess.run([PY, "eval.py", "--ckpt", str(out / "last.pt"), "--split", split, "--wandb", a.wandb], cwd=HERE, check=True)
        print(f"\nCheckpoint, log.jsonl and eval_*.json are in {out}")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to resume from the last checkpoint.")
    except subprocess.CalledProcessError as e:
        sys.exit(f"{e.cmd[1]} failed (exit code {e.returncode}); see the error above.")
