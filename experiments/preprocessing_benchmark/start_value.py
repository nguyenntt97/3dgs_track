#!/usr/bin/env python3
"""V2 (gyro start value) and repeatability, on small bundle adjustments of the real recording.

  start value: the chirp is broken by a known amount. Does the solver still find the same offset when it starts from
               its usual fixed value, and when it starts from the gyro?
  halves:      the offset solved from the first and from the second half of the recording should agree.

  python start_value.py --out data/preprocessing_benchmark/start_value --summary outputs/preprocessing_benchmark/start_value.json
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = 100.0  # ba_sync.py's fixed start value


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep", type=Path, default=ROOT / "data/preprocessing_benchmark/prep")
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_radegs")
    ap.add_argument("--ba", type=Path, default=ROOT / "data/processed/oic_5f_ais_seq1_ba")
    ap.add_argument("--recording", type=Path, default=ROOT / "data/input/oic_5f_ais/quest/seq1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--max-points", type=int, default=15000)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()

    frames = json.loads((a.prep / "timing.json").read_text())["frames"]
    gyro = json.loads((a.prep / "sync_gyro.json").read_text())["offset_ms"]
    # name: (GoPro times, chirp error in ms, start value, part of the recording)
    cases = {"chirp ok, usual start": ("corrected_ms", 0, DEFAULT, None), "chirp ok, gyro start": ("corrected_ms", 0, gyro, None)}
    for e in (-400, 1500):
        cases[f"chirp {e:+d} ms, usual start"] = ("corrected_ms", e, DEFAULT, None)
        cases[f"chirp {e:+d} ms, gyro start"] = ("corrected_ms", e, gyro - e, None)
    for v, key in (("V0", "raw_ms"), ("V1", "corrected_ms")):
        cases[f"{v}, first half"] = (key, 0, DEFAULT, (0, 0.5))
        cases[f"{v}, second half"] = (key, 0, DEFAULT, (0.5, 1))

    def run(item):
        name, (key, e, start, part) = item
        d = a.out / name.replace(" ", "_").replace(",", "")
        d.mkdir(parents=True, exist_ok=True)
        (d / "times.json").write_text(json.dumps({f"gopro_{s}.png": f[key] + e for s, f in frames.items()}))
        cmd = [sys.executable, str(ROOT / "src/ba_sync.py"), "--dataset", str(a.dataset), "--traj", str(a.ba / "quest_traj.npz"),
               "--recording", str(a.recording), "--tracks", str(a.ba / "colmap/tracks.npz"), "--out", str(d),
               "--time-overrides", str(d / "times.json"), "--init-gopro-offset-ms", str(start), "--refine-gopro-focal",
               "--refine-gopro-distortion", "--max-points", str(a.max_points), "--iters", str(a.iters), "--no-dataset"]
        if part:
            cmd += ["--time-range", str(part[0]), str(part[1]), "--no-drift"]
        with open(d / "run.out", "w") as f:
            ok = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode == 0
        print("done" if ok else "FAILED", name, flush=True)
        if not ok:
            return dict(case=name, failed=True)
        r = json.loads((d / "ba_result.json").read_text())
        g = r["reprojection_final"]["gopro"]
        # the solved offset plus the injected error is the offset with respect to the undamaged chirp
        return dict(case=name, start_error_ms=start + e - DEFAULT, offset_ms=r["time_offsets_ms"]["gopro"] + e,
                    gopro_px_p50=g["p50"], gopro_obs=g["n"], failed=False)

    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(run, cases.items()))
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    a.summary.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
