#!/usr/bin/env python3
"""Level A, solver part: can ba_sync.py recover a known clock error?

The Quest right camera shares a clock with the left one. It is relabelled as the "GoPro" stream (a foreign device),
its timestamps are damaged by a known amount, and the bundle adjustment has to find it. Truth is known up to the
right camera's own offset, measured in the clean case.

  python inject.py --out data/preprocessing_benchmark/levelA --summary outputs/preprocessing_benchmark/levelA_ba.json
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ba_common import load_tracks, read_dataset, slot_ts, stream_of, write_images_txt  # noqa: E402

LATE = 1000 / 59.94005994
CASES = {"clean": {}, **{f"offset {o:+d} ms": dict(offset=o) for o in (-120, -60, -20, 20, 60, 120)},
         "drift -50 ppm": dict(ppm=-50), "drift +50 ppm": dict(ppm=50),
         "pose noise 0.1 deg, white": dict(white=0.1), "pose noise 0.5 deg, slow": dict(slow=0.5),
         "every 2nd frame 16.7 ms late": dict(alternate=LATE)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_radegs")
    ap.add_argument("--ba", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_ba")
    ap.add_argument("--recording", type=Path, default=ROOT / "data/input/oic_5f_ais/quest/seq1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--max-points", type=int, default=15000)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()

    # pseudo recording: left + (right renamed to gopro)
    ds = a.out / "dataset"
    (ds / "sparse/0").mkdir(parents=True, exist_ok=True)
    cams, images = read_dataset(a.dataset)
    ren = lambda n: n.replace("right_", "gopro_")  # noqa: E731
    images = [im for im in images if stream_of(im["name"]) != "gopro"]
    (ds / "sparse/0/cameras.txt").write_text((a.dataset / "sparse/0/cameras.txt").read_text())
    write_images_txt(ds / "sparse/0/images.txt", [(ren(im["name"]), im["cam"], im["c2w"]) for im in images])
    tr = load_tracks(a.ba / "colmap/tracks.npz")
    names = np.array([str(n) for n in tr["image_names"]])
    keep_im = np.array([stream_of(n) != "gopro" for n in names])
    m = keep_im[tr["obs_img"]]
    new = np.cumsum(keep_im) - 1
    np.savez_compressed(a.out / "tracks.npz", image_names=np.array([ren(n) for n in names[keep_im]]),
                        obs_img=new[tr["obs_img"][m]].astype(np.int32), obs_uv=tr["obs_uv"][m], obs_pt=tr["obs_pt"][m],
                        points=tr["points"])
    traj = dict(np.load(a.ba / "quest_traj.npz"))
    (a.out / "extrinsic.json").write_text(json.dumps(dict(T_quest_left_from_gopro=traj["T_left_right"].tolist())))
    right = sorted(slot_ts(im["name"]) for im in images if stream_of(im["name"]) == "right")
    base = np.array(right, np.float64)
    mid = float(np.median(base))

    def run(item):
        name, c = item
        d = a.out / name.replace(" ", "_").replace(",", "")
        d.mkdir(parents=True, exist_ok=True)
        t = base + c.get("offset", 0) + c.get("ppm", 0) * 1e-6 * (base - mid)
        t[1::2] += c.get("alternate", 0)
        (d / "times.json").write_text(json.dumps({f"gopro_{r}.png": float(x) for r, x in zip(right, t)}))
        tj = dict(traj)
        if "white" in c or "slow" in c:
            rng = np.random.default_rng(0)
            n = len(tj["t_ms"])
            if "white" in c:
                e = rng.standard_normal((n, 3)) * c["white"]
            else:  # smooth error: random values every 5 s, interpolated
                k = np.arange(tj["t_ms"][0], tj["t_ms"][-1] + 5000, 5000.0)
                kv = rng.standard_normal((len(k), 3)) * c["slow"]
                e = np.stack([np.interp(tj["t_ms"], k, kv[:, i]) for i in range(3)], 1)
            c2w = tj["c2w_left"].copy()
            c2w[:, :3, :3] = c2w[:, :3, :3] @ Rotation.from_rotvec(np.radians(e) / np.sqrt(3)).as_matrix()
            tj["c2w_left"] = c2w
        np.savez(d / "traj.npz", **tj)
        with open(d / "run.out", "w") as f:
            subprocess.run([sys.executable, str(ROOT / "src/ba_sync.py"), "--dataset", str(ds), "--traj", str(d / "traj.npz"),
                            "--recording", str(a.recording), "--tracks", str(a.out / "tracks.npz"), "--out", str(d),
                            "--extrinsic", str(a.out / "extrinsic.json"), "--time-overrides", str(d / "times.json"),
                            "--init-gopro-offset-ms", "0", "--max-points", str(a.max_points), "--iters", str(a.iters),
                            "--no-dataset"], check=True, stdout=f, stderr=subprocess.STDOUT)
        r = json.loads((d / "ba_result.json").read_text())
        print("done", name, flush=True)
        return name, r

    with ThreadPoolExecutor(a.jobs) as ex:
        res = dict(ex.map(run, CASES.items()))
    ref = res["clean"]
    rows = []
    for name, c in CASES.items():
        r = res[name]
        inj = c.get("offset", 0)
        rows.append(dict(case=name, offset_ms=r["time_offsets_ms"]["gopro"], drift_ppm=r["gopro_drift_ppm"],
                         offset_error_ms=r["time_offsets_ms"]["gopro"] + inj - ref["time_offsets_ms"]["gopro"],
                         drift_error_ppm=r["gopro_drift_ppm"] + c.get("ppm", 0) - ref["gopro_drift_ppm"],
                         readout_ms=r["gopro_readout_ms"], right_px_p50=r["reprojection_final"]["gopro"]["p50"],
                         left_px_p50=r["reprojection_final"]["left"]["p50"]))
    scored = [r for r in rows if "late" not in r["case"]]
    ok = all(abs(r["offset_error_ms"]) <= 1 and abs(r["drift_error_ppm"]) <= 5 for r in scored)
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    a.summary.write_text(json.dumps(dict(rows=rows, passed=ok), indent=1))
    for r in rows:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
    print("solver recovery", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
