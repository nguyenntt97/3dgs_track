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
    ap.add_argument("--out", type=Path, default=None, help="default: data/deepba_runs/co3d_<steps>, plus _linear with --anneal linear")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="compile training iterations with torch.compile")
    ap.add_argument("--wandb", choices=["online", "offline", "off"], default="online", help="Weights & Biases logging (project deepba-co3d)")
    a = ap.parse_args()
    out = (a.out or ROOT / f"data/deepba_runs/co3d_{a.steps}{'_linear' if a.anneal == 'linear' else ''}").resolve()
    print("python:", PY, "\noutput:", out, flush=True)
    try:
        if not a.eval_only:
            subprocess.run([PY, "train.py", "--steps", str(a.steps), "--batch", str(a.batch), "--anneal", a.anneal, "--warmup", str(a.warmup), "--resume", "--out", str(out), "--wandb", a.wandb, "--compile" if a.compile else "--no-compile"], cwd=HERE, check=True)
        for split, note in (("test_w35", "35 % window: compare this one with the paper"), ("test", "whole video: harder than the paper's setting")):
            print(f"\n=== {split} ({note})", flush=True)
            subprocess.run([PY, "eval.py", "--ckpt", str(out / "last.pt"), "--split", split, "--wandb", a.wandb], cwd=HERE, check=True)
        print(f"\nCheckpoint, log.jsonl and eval_*.json are in {out}")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to resume from the last checkpoint.")
    except subprocess.CalledProcessError as e:
        sys.exit(f"{e.cmd[1]} failed (exit code {e.returncode}); see the error above.")
