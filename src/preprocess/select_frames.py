#!/usr/bin/env python3
"""Stage 3: for every Quest-left frame, take the least blurred real GoPro frame nearby.

Blur is the rotation during the exposure (gyro), so it does not depend on scene content. Repeats are never chosen, no
frame is used twice, and a frame may be at most half a Quest interval away from its slot. Slots listed in --keep (the
benchmark's held-out moments) keep the frame they already have.

Writes a copy of audit.py's timing.json with the new choice per slot (same keys, plus `changed`).

  python src/preprocess/select_frames.py --timing DIR/timing.json --keep split.json --out DIR/timing_select.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess.audit import chirp_ms, first_copies, rotation_during  # noqa: E402
from preprocess.gpmf import read_gpmf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timing", type=Path, required=True)
    ap.add_argument("--keep", type=Path, default=None, help="split json: these gopro_<slot>.png are left as they are")
    ap.add_argument("--max-gap-s", type=float, default=0.5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    T = json.loads(a.timing.read_text())
    rec, video = Path(T["recording"]), Path(T["video"])
    meta = json.loads((rec / "gopro_synced_timestamps.json").read_text())
    sync = json.loads((rec / "gopro_sync.json").read_text())
    fps = T["container_fps"]
    rep = np.load(a.timing.parent / "frame_diffs.npz")["repeat"]
    real = np.flatnonzero(first_copies(rep) == np.arange(len(rep)))
    imu = read_gpmf(video)
    ts, sh = imu["SHUT"][0], imu["SHUT"][1][:, 0]
    j = np.clip(np.searchsorted(ts, real / fps), 1, len(ts) - 1)
    j -= (real / fps - ts[j - 1]) < (ts[j] - real / fps)
    exp_s = sh[j]
    blur = rotation_during(imu["GYRO"], real / fps, exp_s)
    t_real = chirp_ms(real, fps, meta, sync)

    slots = np.array(sorted(int(s) for s in T["frames"]))
    held = set(json.loads(a.keep.read_text())["images"]) if a.keep else set()
    kept = {s: T["frames"][str(s)] for s in slots if f"gopro_{s}.png" in held}
    used = {f["first_copy"] for f in kept.values()}
    # a slot's window is centred on the frame it has now, so the constant GoPro-Quest offset plays no role
    centre = np.array([T["frames"][str(s)]["corrected_ms"] for s in slots])
    half = 0.5 * np.median(np.diff(slots))
    cand = [(blur[k], int(s), int(k)) for s, c in zip(slots, centre) if s not in kept
            for k in np.flatnonzero(np.abs(t_real - c) <= half)]
    choice = {}
    for _, s, k in sorted(cand):  # least blurred first
        if s not in choice and int(real[k]) not in used:
            choice[s] = k
            used.add(int(real[k]))
    frames, dropped = {}, 0
    for s in slots:
        old = T["frames"][str(s)]
        if s in kept:
            frames[str(s)] = dict(old, changed=False)
        elif s in choice:
            k = choice[s]
            frames[str(s)] = dict(index=int(real[k]), first_copy=int(real[k]), raw_ms=float(t_real[k]), corrected_ms=float(t_real[k]),
                                  exposure_ms=float(1000 * exp_s[k]), blur_deg=float(blur[k]), changed=int(real[k]) != old["first_copy"])
        else:
            frames[str(s)] = dict(old, changed=False)
            dropped += 1
    t = np.sort([f["corrected_ms"] for f in frames.values()])
    train = [str(s) for s in slots if s not in kept]
    b0, b1 = (np.median([F[s]["blur_deg"] for s in train]) for F in (T["frames"], frames))
    checks = dict(no_coverage_gap=bool(np.diff(t).max() <= 1000 * a.max_gap_s), blur_not_worse=bool(b1 <= b0),
                  no_frame_twice=len({f["first_copy"] for f in frames.values()}) == len(frames))
    out = {**{k: v for k, v in T.items() if k != "frames"}, "checks": checks, "frames": frames}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(slots=len(slots), kept=len(kept), changed=sum(f["changed"] for f in frames.values()), no_free_candidate=dropped,
                          window_ms=float(half), gap_max_ms=float(np.diff(t).max()), blur_deg_median_before=float(b0),
                          blur_deg_median_after=float(b1), checks=checks), indent=1))
    if not all(checks.values()):
        sys.exit("[select] FAILED: " + ", ".join(k for k, v in checks.items() if not v))


if __name__ == "__main__":
    main()
