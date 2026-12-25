#!/usr/bin/env python
"""Train one 10k-step run per guessed detail, one after another, and print a table on the 35 % window test.

  python src/deepba/run_ablations.py                  # all runs; rerun the same command to resume
  python src/deepba/run_ablations.py --only eq11-literal epi-literal

Each run is run_train.py with one option changed; outputs go to data/deepba_runs/co3d_<steps>_<option>.
"baseline" repeats the default setup, to measure run-to-run noise (the old co3d_10000 run had no torch.compile).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = "/media/nguyen/conda/envs/deepba/bin/python"
RUNS = {                                    # name: (options, output-folder suffix as run_train.py names it)
    "baseline":     ([], "_rerun"),
    "loss-sum":     (["--loss-reduce", "sum"], "_losssum"),
    "eq11-literal": (["--eq11", "literal"], "_eq11literal"),
    "epi-literal":  (["--epi", "literal"], "_epiliteral"),
    "noise-0.1":    (["--noise", "0.1"], "_noise0.1"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--only", nargs="+", choices=list(RUNS), default=list(RUNS))
    ap.add_argument("--wandb", choices=["online", "offline", "off"], default="online")
    a = ap.parse_args()
    out = lambda n: ROOT / f"data/deepba_runs/co3d_{a.steps}{RUNS[n][1]}"
    try:
        for n in a.only:
            if (out(n) / "eval_test_w35.json").exists():
                print(f"=== {n}: already scored, skipped", flush=True); continue
            print(f"\n=== {n} ({' '.join(RUNS[n][0]) or 'default guesses'}) -> {out(n)}", flush=True)
            extra = ["--out", str(out(n))]
            subprocess.run([PY, str(HERE / "run_train.py"), "--steps", str(a.steps), "--splits", "test_w35", "--name", f"abl-{n}",
                            "--wandb", a.wandb, *RUNS[n][0], *extra], check=True)
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to resume.")
    except subprocess.CalledProcessError as e:
        sys.exit(f"run failed (exit code {e.returncode}); see the error above. Rerun to resume.")
    rows = {"co3d_10000 (old run, no compile)": ROOT / "data/deepba_runs/co3d_10000/eval_test_w35.json"} | \
           {n: out(n) / "eval_test_w35.json" for n in RUNS}
    print("\n| 35 % window test, 203 scenes | RRA@15 | RTA@15 | AUC@30 | AUC@30 + classical BA |\n|---|---|---|---|---|")
    for n, p in rows.items():
        if p.exists():
            m = json.load(open(p))["mean"]
            print(f"| {n} | " + " | ".join(f"{x:.1f}" for x in m["ours"]) + f" | {m['ours + classical BA'][2]:.1f} |")
    print("| DeepBA, paper | 97.4 | 89.2 | 78.6 | 84.6 |")
