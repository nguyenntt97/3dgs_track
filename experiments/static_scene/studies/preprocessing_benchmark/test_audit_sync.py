#!/usr/bin/env python3
"""Level A, CPU part: known-answer tests for repeat detection and gyro sync.

Repeats: real frames from three parts of the video (slowest, typical, fastest rotation) are re-encoded with known
repeat patterns, including none at all, and must be recovered exactly.
Gyro: the chirp clock is broken by a known offset / drift, and gyro noise is added; the offset must follow.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from preprocess.audit import detect_repeats, frame_diffs  # noqa: E402
from preprocess.gpmf import read_gpmf  # noqa: E402
from preprocess.sync_gyro import gyro_offset, headset_rate  # noqa: E402

W, H, N = 676, 380, 150  # frame size and number of real frames per clip


def real_frames(video, start_s):
    """N real frames (every second frame of the file) as raw grey video."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-ss", f"{start_s:.3f}", "-i", str(video), "-map", "0:v:0",
                          "-vsync", "passthrough", "-frames:v", str(2 * N + 2), "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "-"],
                         check=True, stdout=subprocess.PIPE).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    d = np.abs(np.diff(f[:, ::4, ::4].astype(np.int16), axis=0)).mean((1, 2))
    out = f[int(d[::2].mean() < d[1::2].mean())::2][:N]  # start on a first copy, whatever the seek landed on
    # a seek can duplicate a frame: make sure the clip used as ground truth has no repeats of its own
    assert len(out) == N and np.abs(np.diff(out.astype(np.int16), axis=0)).mean((1, 2)).min() > 0.3, "clip has repeats"
    return out


def patterns(rng):
    cad32 = np.tile([3, 2], N)[:N]
    rand = np.ones(N, int)
    rand[rng.choice(np.arange(5, N), N // 10, replace=False)] = 2
    return {"none": np.ones(N, int), "every frame twice": np.full(N, 2), "3:2 cadence": cad32, "random 10%": rand}


def test_repeats(video, gyro):
    t, w = gyro
    sp = np.linalg.norm(w, axis=1)
    win = np.arange(12, t[-1] - 12, 6.0)
    m = np.array([sp[(t >= s) & (t < s + 5)].mean() for s in win])
    starts = {"slowest": win[m.argmin()], "median": win[np.argsort(m)[len(m) // 2]], "fastest": win[m.argmax()]}
    pats = patterns(np.random.default_rng(0))

    def one(job):
        (seg, fr), (pname, cnt) = job
        truth = np.concatenate([[i > 0 for i in range(c)] for c in cnt])
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", "60",
                            "-i", "-", "-c:v", "libx264", "-threads", "4", "-crf", "18", "-pix_fmt", "yuv420p", f.name],
                           input=np.repeat(fr, cnt, axis=0).tobytes(), check=True)
            det = detect_repeats(frame_diffs(Path(f.name), 4))
        return dict(segment=seg, pattern=pname, frames=len(truth), true_repeats=int(truth.sum()),
                    missed=int((truth & ~det).sum()), false_alarms=int((det & ~truth).sum()))

    with ThreadPoolExecutor(4) as ex:
        frames = dict(zip(starts, ex.map(lambda s: real_frames(video, s), starts.values())))
        return list(ex.map(one, [(s, p) for s in frames.items() for p in pats.items()]))


def test_gyro(recording, gyro):
    sync = json.loads((recording / "gopro_sync.json").read_text())
    t, w = gyro
    base = sync["unix0_ms"] + (t - sync["offset_s"]) / sync["rate"] * 1000.0
    th, wh = headset_rate(recording)
    ref = gyro_offset(th, wh, base, w)
    mid = base.mean()
    cases = [("chirp off by", o, 0.0, 0.0) for o in (-1500.0, -400.0, 400.0, 1500.0)] + \
            [("drift", 0.0, d, 0.0) for d in (-50.0, 50.0)] + [("gyro noise 0.05 rad/s", 0.0, 0.0, 0.05)]
    rng = np.random.default_rng(0)

    def one(c):
        name, off, ppm, noise = c
        r = gyro_offset(th, wh, base + off + ppm * 1e-6 * (base - mid), w + noise * rng.standard_normal(w.shape))
        return dict(case=name, injected_ms=off, injected_ppm=ppm, offset_error_ms=r["offset_ms"] + off - ref["offset_ms"],
                    drift_error_ppm=r["drift_ppm"] + ppm - ref["drift_ppm"], spread_ms=r["spread_ms"])

    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(one, cases))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    gyro = read_gpmf(a.video, ("GYRO",))["GYRO"]
    rep, gy = test_repeats(a.video, gyro), test_gyro(a.recording, gyro)
    ok_r = all(r["missed"] == 0 and r["false_alarms"] == 0 for r in rep)
    ok_g = all(abs(r["offset_error_ms"]) <= 1 and abs(r["drift_error_ppm"]) <= 5 for r in gy)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(repeats=rep, gyro=gy, repeats_pass=ok_r, gyro_pass=ok_g), indent=1))
    for r in rep:
        print(r)
    for r in gy:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    print("repeat detection", "PASS" if ok_r else "FAIL", "| gyro sync", "PASS" if ok_g else "FAIL")
    sys.exit(0 if ok_r and ok_g else 1)


if __name__ == "__main__":
    main()
