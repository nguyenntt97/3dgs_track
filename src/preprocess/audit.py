#!/usr/bin/env python3
"""Stage 1: audit a Quest + GoPro recording and give every extracted GoPro frame its real capture time.

GoPro cameras can store each real frame several times to fill the file's nominal rate (seen with Auto Low Light:
33.3 ms exposure in a 59.94 fps file). A repeat is stamped late. Here repeats are found by differencing consecutive
video frames and mapped to the first copy.

Writes <out>/timing.json:
  frames[slot] = {index, first_copy, raw_ms, corrected_ms, exposure_ms, blur_deg}
where slot is the Quest-left timestamp (as in gopro_<slot>.png). Times are on the chirp-sync clock, without the
constant offset that sync_gyro.py / ba_sync.py estimate. blur_deg is the rotation during the exposure (gyro).

  python src/preprocess/audit.py --recording data/input/X/quest/seq1 --video data/input/X/gopro/seq1.MP4 --out DIR
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.gpmf import read_gpmf  # noqa: E402

THUMB = (338, 190)


def frame_diffs(video: Path, threads: int = 16) -> np.ndarray:
    """Mean absolute grey-level difference between consecutive video frames (thumbnail size)."""
    w, h = THUMB
    pr = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", str(threads), "-i", str(video), "-map", "0:v:0", "-vsync",
                           "passthrough", "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    prev, out = None, []
    while True:
        b = pr.stdout.read(w * h)
        if len(b) < w * h:
            break
        a = np.frombuffer(b, np.uint8).astype(np.int16)
        if prev is not None:
            out.append(np.abs(a - prev).mean())
        prev = a
    if pr.wait():
        raise RuntimeError(f"ffmpeg failed on {video}")
    return np.asarray(out)


def detect_repeats(diffs: np.ndarray, ratio: float = 0.1, abs_max: float = 0.3, half_window: int = 7) -> np.ndarray:
    """(n_frames,) bool, True where a frame repeats the one before it.

    A repeat differs from its predecessor only by codec noise, so its difference is both tiny and far below the
    differences around it. The second condition keeps slow or static segments from being called repeats."""
    n = len(diffs)
    rep = np.zeros(n + 1, bool)
    for i in range(n):
        near = np.sort(diffs[max(0, i - half_window): i + half_window + 1])
        ref = np.median(near[-max(3, len(near) // 4):])  # typical difference between real frames nearby
        rep[i + 1] = diffs[i] < abs_max and diffs[i] < ratio * ref
    return rep


def first_copies(rep: np.ndarray) -> np.ndarray:
    idx = np.arange(len(rep))
    return np.maximum.accumulate(np.where(rep, 0, idx))


def chirp_ms(frame_index, fps, meta, sync):
    s = np.asarray(frame_index, np.float64) / fps + meta["lag_ms"] / 1000.0
    return sync["unix0_ms"] + (s - sync["offset_s"]) / sync["rate"] * 1000.0


def rotation_during(gyro, t0_s, dur_s):
    """Rotation (deg) of the camera over [t0, t0 + dur], from the gyro magnitude."""
    t, w = gyro
    speed = np.degrees(np.linalg.norm(w, axis=1))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))])
    return np.interp(t0_s + dur_s, t, cum) - np.interp(t0_s, t, cum)


def stream_stats(ts):
    d = np.diff(np.sort(np.asarray(ts, np.float64)))
    return dict(n=len(ts), rate_hz=round(1000 / d.mean(), 3), gap_median_ms=float(np.median(d)), gap_max_ms=float(d.max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((a.recording / "gopro_synced_timestamps.json").read_text())
    sync = json.loads((a.recording / "gopro_sync.json").read_text())
    fps = float(meta["gopro_fps"])
    imu = read_gpmf(a.video)
    diffs = frame_diffs(a.video)
    rep = detect_repeats(diffs)
    first = first_copies(rep)
    n_real = int((~rep).sum())

    idx = np.asarray(meta["gopro_frame_indices"])
    ok = idx >= 0
    fc = first[np.clip(idx, 0, len(first) - 1)]
    raw, cor = chirp_ms(idx, fps, meta, sync), chirp_ms(fc, fps, meta, sync)
    if "SHUT" in imu:
        ts, sh = imu["SHUT"][0], imu["SHUT"][1][:, 0]
        exp_s = sh[np.abs(ts[None] - (fc / fps)[:, None]).argmin(1)]
    else:
        exp_s = np.full(len(idx), np.nan)
    blur = rotation_during(imu["GYRO"], fc / fps, exp_s) if "GYRO" in imu else np.full(len(idx), np.nan)

    streams = {}
    for s in ("left_camera", "right_camera", "left_depth", "right_depth"):
        p = a.recording / f"{s}_timestamps.json"
        if p.exists():
            streams[s] = stream_stats(json.loads(p.read_text())["timestamps_ms"])
    hmd = np.genfromtxt(a.recording / "hmd_poses.csv", delimiter=",", names=True)
    streams["hmd_pose"] = stream_stats(hmd["unix_time"])

    n_shut = len(imu["SHUT"][0]) if "SHUT" in imu else None
    checks = dict(
        streams_present=all(k in streams for k in ("left_camera", "right_camera", "left_depth", "right_depth")),
        imu_present="GYRO" in imu,
        exposure_fits_real_rate=bool(np.nanmax(exp_s) <= 1.02 * len(rep) / fps / n_real) if n_shut else None,
        exposure_samples_match_real_frames=bool(abs(n_shut - n_real) <= 0.02 * n_real) if n_shut else None,
    )
    res = dict(
        video=str(a.video), recording=str(a.recording), container_fps=fps, n_video_frames=len(rep), n_real_frames=n_real,
        real_fps=n_real / len(rep) * fps, repeat_fraction=float(rep.mean()), n_exposure_samples=n_shut,
        extracted=int(ok.sum()), extracted_repeats=int((ok & (fc != idx)).sum()),
        late_ms_max=float((raw - cor)[ok].max()), exposure_ms_median=float(np.nanmedian(exp_s) * 1000),
        blur_deg_median=float(np.nanmedian(blur)), streams=streams, checks=checks,
        frames={str(t): dict(index=int(i), first_copy=int(j), raw_ms=float(r), corrected_ms=float(c),
                             exposure_ms=float(e * 1000), blur_deg=float(b))
                for t, i, j, r, c, e, b, k in zip(meta["timestamps_ms"], idx, fc, raw, cor, exp_s, blur, ok) if k},
    )
    (a.out / "timing.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(a.out / "frame_diffs.npz", diffs=diffs, repeat=rep)
    print(json.dumps({k: v for k, v in res.items() if k != "frames"}, indent=1))
    if not all(v is not False for v in checks.values()):
        sys.exit("[audit] FAILED: " + ", ".join(k for k, v in checks.items() if v is False))


if __name__ == "__main__":
    main()
