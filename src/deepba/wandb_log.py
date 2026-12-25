"""Optional Weights & Biases logging. Training never stops because of it: if wandb cannot start, a warning is printed.

The run id is kept in <out>/wandb_id.txt, so resuming and the final evaluation continue the same wandb run. When a run is
first created for a folder that already has a log.jsonl, the earlier history is uploaded too.
Only metrics, hyper-parameters and GPU/system statistics are sent: no code, git diff, file paths or console output.
"""
import json
import uuid
from pathlib import Path

VAL = ("RRA@15", "RTA@15", "AUC@30")


class Logger:
    def __init__(self, out, config=None, mode="online", project="deepba-co3d", name=None, tags=None):
        self.run = None
        if mode == "off":
            return
        out = Path(out); idf = out / "wandb_id.txt"; new = not idf.exists()
        try:
            import wandb
            self.wandb = wandb; rid = uuid.uuid4().hex[:10] if new else idf.read_text().strip()
            self.run = wandb.init(project=project, name=name or out.name, tags=tags or None, id=rid, resume="allow", mode=mode, dir=str(out), config=config,
                                  settings=wandb.Settings(disable_git=True, save_code=False, disable_code=True, x_disable_meta=True, console="off", init_timeout=60))
            self.run.define_metric("step"); self.run.define_metric("*", step_metric="step")
            if new:
                idf.write_text(rid); h = out / "log.jsonl"
                for line in (h.read_text().splitlines() if h.exists() else []):
                    self.log(json.loads(line))
        except Exception as e:
            print(f"wandb is off for this run: {type(e).__name__}: {e}", flush=True); self.run = None

    def log(self, row):
        """row: {"step": n, metric: value, ...}; pose metrics go under val/, everything else under train/."""
        if self.run:
            self.run.log({k if k == "step" else f"{'val' if k in VAL else 'train'}/{k}": v for k, v in row.items()})

    def table(self, split, rows, keys, summary):
        if self.run:
            self.run.log({f"test/{split}": self.wandb.Table(columns=["method", *keys], data=[[k, *v] for k, v in rows.items()])})
            self.run.summary.update({f"test/{split}/{m}/{k}": x for m, v in summary.items() for k, x in zip(keys, v)})

    def finish(self):
        if self.run:
            self.run.finish()
