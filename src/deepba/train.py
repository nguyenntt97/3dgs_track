"""Train DeepBA: 100 refinement iterations per step, gradients through the first 12 plus 12 random later ones (Appendix D).

--overfit N trains and evaluates on the first N training scenes (the go/no-go check).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data import collate, load_scene, sample_train, subgraph
from metrics import pair_errors, summarize
from model import DeepBA, detach, model_opts, gt_terms, init_state, loss_fn, prepare, run, update
from wandb_log import Logger

ROOT = Path(__file__).resolve().parents[2]


def evaluate(model, scenes, K=100, gt_focal=False):
    model.eval(); res = []
    for s in scenes:
        n = len(s["R"]); g0 = subgraph(s)
        if g0 is None:
            res.append(summarize(*(np.full(n * (n - 1) // 2, np.inf),) * 2)); continue
        st = run(model, prepare(collate([g0])), K, gt_focal=gt_focal)
        res.append(summarize(*pair_errors(st["R"].cpu(), st["t"].cpu(), g0["R"], g0["t"])))
    model.train()
    return {k: round(float(np.mean([r[k] for r in res])), 1) for k in res[0]}


def lr_factor(n, steps, warmup, anneal="cos"):
    """Learning rate at step n as a fraction of the peak: linear warmup, then cosine or straight-line decay."""
    up = (n + 1) / warmup
    if anneal == "linear":                                              # one-cycle shape as in RAFT: decay starts when warmup ends
        return min(up, max(0.0, (steps - n) / max(1, steps - warmup)) + 1e-4, 1.0)
    return min(up, 0.5 * (1 + math.cos(math.pi * min(1, n / steps))) + 0.01)


DEFAULTS = dict(anneal="cos", noise=0.05, eq11="rotated", epi="aspect", loss_reduce="mean")


def ablation_tags(a):
    """wandb tags: 'baseline' or the options that differ from the default guesses, e.g. ['eq11=literal']."""
    t = [f"{k}={getattr(a, k):g}" if isinstance(getattr(a, k), float) else f"{k}={getattr(a, k)}"
         for k, d in DEFAULTS.items() if getattr(a, k) != d]
    return (t or ["baseline"]) + [f"steps={a.steps}", f"batch={a.batch}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=Path, default=ROOT / "data/co3dv2/matches")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=4, help="scene graphs per step (GUESS)")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=500, help="steps of linear warmup")
    ap.add_argument("--anneal", choices=["cos", "linear"], default="cos", help="decay after warmup (GUESS: the paper only gives the peak rate)")
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.05, help="std of the initial state noise (GUESS)")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--eq11", choices=["rotated", "literal"], default="rotated", help="relative-pose averaging (GUESS: rotated)")
    ap.add_argument("--epi", choices=["aspect", "literal"], default="aspect", help="epipolar feature units (GUESS: aspect)")
    ap.add_argument("--name", default=None, help="wandb run name (default: the output folder name)")
    ap.add_argument("--loss-reduce", choices=["mean", "sum"], default="mean", help="over the 24 supervised iterations; Eq. 17 sums")
    ap.add_argument("--max-matches", type=int, default=512)
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="compile per-iteration steps with torch.compile(dynamic=True)")
    ap.add_argument("--wandb", choices=["online", "offline", "off"], default="off")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True; torch.set_float32_matmul_precision("high")
    if a.synthetic:
        from test_deepba import synthetic
        scenes = []
        for k in range(max(1, a.overfit)):
            g = synthetic(8, 200, k)[0]; g["offsets"] = np.arange(len(g["pairs"]) + 1) * 200; scenes.append(g)
        val = scenes
    else:
        # Validation scenes are training-split sequences held out from training; the test split is never used here.
        files = sorted((a.matches / "train").glob("*.npz")); np.random.default_rng(0).shuffle(files)
        n_val = 0 if a.overfit else 40
        val = [load_scene(f) for f in files[:n_val]]; scenes = [load_scene(f) for f in files[n_val:]]
        scenes = [s for s in scenes if len(s["pairs"]) >= 3]
        if a.overfit:
            scenes = val = scenes[:a.overfit]
        else:
            ten = lambda s: subgraph(s, np.random.default_rng(0).permutation(len(s["R"]))[:10])
            for k, s in enumerate(val):
                g = ten(s)
                if g is not None:
                    g["offsets"] = np.concatenate([[0], np.cumsum(np.bincount(g["pid"], minlength=len(g["pairs"])))])
                    val[k] = g
    print(len(scenes), "training scenes,", len(val), "validation scenes", flush=True)
    model = DeepBA(**model_opts(vars(a))).cuda(); opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: lr_factor(n, a.steps, a.warmup, a.anneal))
    start, ck = 0, a.out / "last.pt"
    if a.resume and ck.exists():
        c = torch.load(ck, weights_only=False); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); start = c["step"]
        for k, old in (("anneal", "cos"), ("warmup", 500), ("steps", a.steps), ("eq11", "rotated"), ("epi", "aspect"), ("loss_reduce", "mean"), ("noise", 0.05)):
            if c["args"].get(k, old) != getattr(a, k):
                print(f"warning: this checkpoint was trained with --{k} {c['args'].get(k, old)}, continuing with {getattr(a, k)}", flush=True)
        rng = np.random.default_rng(a.seed + start)
    wb = Logger(a.out, {k: v for k, v in vars(a).items() if k not in ("out", "matches", "wandb", "resume")} |
                dict(params=sum(p.numel() for p in model.parameters()), train_scenes=len(scenes)), a.wandb,
                name=a.name, tags=ablation_tags(a))
    def _step_nograd(s, g):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            d = model(s, g)
        with torch.no_grad():
            return detach(update(s, d))

    def _step_grad(s, g, gt):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = model(s, g)
        s_next = update(s, d)
        L, parts = loss_fn(s_next, d, g, gt)
        return s_next, L, parts

    if a.compile:
        step_nograd = torch.compile(_step_nograd, dynamic=True)
        step_grad = torch.compile(_step_grad, dynamic=True)
    else:
        step_nograd, step_grad = _step_nograd, _step_grad
    log, agg, skipped = open(a.out / "log.jsonl", "a"), [], 0
    bar = tqdm(range(start, a.steps), initial=start, total=a.steps, desc="train", unit="step", dynamic_ncols=True, smoothing=0.05)
    for step in bar:
        gs = []
        while len(gs) < a.batch:
            s = scenes[rng.integers(len(scenes))]
            q = subgraph(s, rng=rng, max_matches=a.max_matches) if a.overfit and len(s["R"]) <= 10 else sample_train(s, rng, max_matches=a.max_matches)
            if q is not None:
                gs.append(q)
        g = prepare(collate(gs)); gt = gt_terms(g)
        g_t = {k: v for k, v in g.items() if k != "cam_off"}            # drop numpy cam_off so Dynamo does not guard on it
        late = set((12 + rng.choice(a.K - 12, min(12, a.K - 12), replace=False)).tolist()) | set(range(12))
        s = init_state(g, a.noise); opt.zero_grad(set_to_none=True); first = last = None
        for k in range(a.K):
            if k in late:
                s, L, parts = step_grad(s, g_t, gt)
                (L / (len(late) if a.loss_reduce == "mean" else 1)).backward()   # mean vs sum only matters through clipping
                last = parts; first = first or parts
                s = detach(s)
            else:
                s = step_nograd(s, g_t)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        if torch.isfinite(gn):
            opt.step()
        else:
            skipped += 1
        sched.step()
        agg.append([v.item() for v in last.values()] + [gn.item()])
        if (step + 1) % 10 == 0:
            m = dict(zip([*last, "gn"], np.nanmean(agg[-50:], 0)))
            bar.set_postfix({k: f"{m[k]:.3f}" for k in ("rel", "abs", "fov", "r2d")} | ({"skipped": skipped} if skipped else {}), refresh=False)
        if (step + 1) % 50 == 0:
            row = dict(step=step + 1, skipped=skipped, lr=opt.param_groups[0]["lr"], **{k: round(float(v), 5) for k, v in m.items()})
            log.write(json.dumps(row) + "\n"); log.flush(); wb.log(row); agg = []
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            r = evaluate(model, val); tqdm.write(f"step {step + 1}: validation " + "  ".join(f"{k} {v}" for k, v in r.items()))
            log.write(json.dumps(dict(step=step + 1, **r)) + "\n"); log.flush(); wb.log(dict(step=step + 1, **r))
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1, args=vars(a)), ck)
    wb.finish()


if __name__ == "__main__":
    main()
