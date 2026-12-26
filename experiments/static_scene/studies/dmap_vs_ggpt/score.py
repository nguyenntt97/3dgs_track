"""One scorer for every arm (env ggpt). Reads <WORK>/pred, writes per_sequence.csv and summary.csv/.md to OUT.

Points (GGPT's protocol): robust Sim(3) to the ground truth (pycolmap RANSAC, 3 cm, inlier ratio 0.8, relaxed x3 when it
fails), then the recall under 1..T cm averaged over the integer thresholds (AUC@T).
  auc@T         over all ground-truth pixels; a pixel without a prediction counts as a miss
  auc_valid@T   over the pixels this arm predicts; read it together with `coverage`
Cameras: error of a view pair = max(rotation angle, angle between translation directions, signed), exact area under the
recall curve up to T degrees (pose_auc@T); fov_err in degrees.
"""
import argparse
import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

from common import DATASETS, OUT, WORK, add_args, pred_path, sequences

ARMS = ["vggt", "omega", "ggpt_sfm", "ggpt", "dmap", "dmap_ggpt"]
LABEL = {"vggt": "VGGT-1B (GGPT's input)", "omega": "VGGT-Omega (DMap's input)", "ggpt_sfm": "GGPT SfM points only",
         "ggpt": "GGPT", "dmap": "DMap", "dmap_ggpt": "DMap anchor + GGPT network"}
T_CM, T_DEG = (1, 3, 5, 10), (1, 3, 5, 10, 30)
# mvdvrk is stored in decimetres-like units (median depth ~0.9), so 0.01 unit is what GGPT's paper reports as 1 mm.
SCALE, RANSAC_ERROR = 100.0, 0.03


def align(src, dst, max_error):
    import pycolmap
    pycolmap.set_random_seed(0)
    while True:
        r = pycolmap.estimate_sim3d_robust(src, dst, estimation_options=pycolmap.RANSACOptions(
            max_error=max_error, min_inlier_ratio=0.8))
        if r is not None:
            return r["tgt_from_src"].matrix()
        if max_error > 0.3:
            return pycolmap.estimate_sim3d(src, dst).matrix()
        max_error *= 3


def angle(c, s):
    return np.degrees(np.arctan2(s, c))


def pose_errors(pred, gt):
    e = []
    for i in range(len(gt)):
        for j in range(i + 1, len(gt)):
            rel = []
            for T in (pred, gt):
                R = T[j, :, :3] @ T[i, :, :3].T
                rel.append((R, T[j, :, 3] - R @ T[i, :, 3]))
            (Rp, tp), (Rg, tg) = rel
            D = Rp @ Rg.T
            s = 0.5 * np.linalg.norm([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
            r = angle((np.trace(D) - 1) / 2, s)
            t = angle(tp @ tg, np.linalg.norm(np.cross(tp, tg)))
            e.append(max(r, t) if np.isfinite(r + t) else np.inf)
    return np.array(e)


def score(job):
    import torch
    arm, ds, seq = job
    z = np.load(pred_path(arm, ds, seq))
    gt = torch.load(WORK / "ggpt_stage1" / ds / seq / "gt.bin", map_location="cpu")
    G, M = gt["points"].double().numpy(), gt["point_masks"].numpy()
    P, V = z["pts"], z["mask"]
    assert P.shape == G.shape, (P.shape, G.shape)
    row = dict(arm=arm, dataset=ds, seq=seq, views=len(G), coverage=100 * (V & M).sum() / M.sum(),
               time_s=float(z["time_s"]), peak_gib=float(z["peak_gib"]))
    W2C = gt["extrinsics"].double().numpy()[:, :3, :4]
    e = pose_errors(z["w2c"], W2C)
    for t in T_DEG:
        row[f"pose_auc@{t}"] = 100 * np.maximum(0, 1 - e / t).mean()
    Kg, w = gt["intrinsics"].double().numpy(), G.shape[2]
    fov = lambda K: 2 * np.degrees(np.arctan(w / 2 / K[:, 0, 0]))
    row["fov_err"] = np.abs(fov(z["K"]) - fov(Kg)).mean()
    use = V & M
    if use.sum() < 10:
        return {**row, **{f"auc@{t}": 0.0 for t in T_CM}}
    S = align(P[use].astype(np.float64), G[use], RANSAC_ERROR)
    err = np.linalg.norm(P[use] @ S[:, :3].T + S[:, 3] - G[use], axis=-1) * SCALE
    rec = np.array([(err < k).sum() for k in range(1, 11)], float)
    for t in T_CM:
        row[f"auc@{t}"] = 100 * rec[:t].mean() / M.sum()
        row[f"auc_valid@{t}"] = 100 * rec[:t].mean() / len(err)
    row["median_cm"] = float(np.median(err))
    return row


def main():
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="", help="suffix of the output files")
    a = ap.parse_args()
    jobs, missing = [], defaultdict(list)
    for ds in a.datasets:
        for seq in sequences(ds, a.limit):
            have = {m for m in a.arms if pred_path(m, ds, seq).exists()}
            for m in set(a.arms) - have:
                missing[m].append(f"{ds}/{seq}")
            jobs += [(m, ds, seq) for m in a.arms if m in have]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(score, jobs, chunksize=4))
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"per_sequence{a.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

    # Means over the sequences every arm finished, so that no arm gains by failing on a hard one.
    done = defaultdict(set)
    for r in rows:
        done[r["dataset"], r["seq"]].add(r["arm"])
    common = {k for k, v in done.items() if v >= set(a.arms)}
    cols = [k for k in keys if k not in ("arm", "dataset", "seq", "views")]
    show = [c for c in ("auc@1", "auc@5", "auc@10", "auc_valid@5", "coverage", "pose_auc@1", "pose_auc@5", "fov_err",
                        "time_s", "peak_gib") if c in cols]
    summary, md = [], []
    for ds in a.datasets:
        n = sum(k[0] == ds for k in common)
        if not n:
            continue
        md += [f"\n### {ds} ({n} sequences)\n", "| arm | " + " | ".join(show) + " |", "|---" * (len(show) + 1) + "|"]
        for m in a.arms:
            g = [r for r in rows if r["arm"] == m and (r["dataset"], r["seq"]) in common and r["dataset"] == ds]
            s = {c: float(np.mean([r.get(c, np.nan) for r in g])) for c in cols}
            summary.append(dict(arm=m, dataset=ds, n=n, **s))
            md.append(f"| {LABEL[m]} | " + " | ".join("–" if np.isnan(s[c]) else f"{s[c]:.1f}" if "auc" in c or c == "coverage"
                                                       else f"{s[c]:.2f}" for c in show) + " |")
    if summary:
        with open(OUT / f"summary{a.tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(summary[0])); w.writeheader(); w.writerows(summary)
    head = ["# DMap vs GGPT", "", "auc@T: % of ground-truth pixels within 1..T cm, missing pixels count as misses. "
            "pose_auc@T: degrees. Means over sequences finished by every arm."]
    if missing:
        head += ["", "Missing: " + "; ".join(f"{m}: {len(v)} sequences" for m, v in sorted(missing.items()))]
    text = "\n".join(head + md) + "\n"
    (OUT / f"summary{a.tag}.md").write_text(text)
    print(text)
    for m, v in missing.items():
        print("missing", m, *v[:5], "..." if len(v) > 5 else "")


if __name__ == "__main__":
    main()
