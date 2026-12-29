"""The one scorer for all candidates on TPT-Bench 0015.

Usage: python score.py <prediction.npz> [dev|test]     python score.py --self-test

Prediction, one row per color frame, NaN where the method gives nothing:
  stamp  color frame stamp (ns)
  range  horizontal distance in m from the camera to the FRONT of the body at hip height. For a method with a body mesh, get it from
         surface_range(), which looks along the same rays as the lidar. The lidar sees the front of the body, not the pelvis.
  root   optional, N x 3, pelvis in the color camera frame. Only used for jitter.

Reported, with 95% intervals over 2-second pieces of video:
  error      median absolute range error, cm
  bias       median signed error, cm (positive: too far)
  accel      RMS acceleration of the range error, m/s2, from samples 0.1 s apart. Zero for a perfect track. A frozen result scores the true
             motion (about 2.6), which a noisy tracker can exceed, so read it only together with error and lag
  lag        time shift that best lines the result up with the truth, ms (positive: late)
  missing    share of scored frames without a result
"""
import json
import sys

import numpy as np

from tpt_truth import FRAMES, OUT

HIP_BAND = .75, 1.05  # m above the floor
BINS = (.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 9), (.5, 9)


def hip_points(scan, s):
    Y = np.load(OUT / f"points/{s['stamp'][scan]}.npy").astype(float)
    h = Y @ s["plane"][scan][:3] + s["plane"][scan][3]
    return Y[(h > HIP_BAND[0]) & (h < HIP_BAND[1])]


def surface_range(verts, points, reach=.04):
    """Range of the mesh front along the lidar rays: for each point, the nearest-to-camera vertex within `reach` m of its ray. NaN if missed."""
    if len(points) < 15 or not np.isfinite(verts).all():
        return np.nan
    ray = points / np.linalg.norm(points, axis=1, keepdims=True)
    along = verts @ ray.T
    off = np.linalg.norm(verts, axis=1)[:, None] ** 2 - along ** 2
    r = np.where((off < reach ** 2) & (along > 0), along, np.inf).min(0) * np.hypot(ray[:, 0], ray[:, 2])
    hit = np.isfinite(r)
    return np.median(r[hit]) if hit.mean() > .3 else np.nan


def truth():
    s, f = dict(np.load(OUT / "scans.npz")), dict(np.load(OUT / "frames.npz"))
    r = np.full(len(s["t"]), np.nan)
    for i in np.flatnonzero(s["trust"] == 1):
        p = hip_points(i, s)
        if len(p) >= 15:
            r[i] = np.median(np.hypot(p[:, 0], p[:, 2]))
    j = np.flatnonzero((f["scan"] >= 0) & np.isfinite(r[f["scan"]]))
    t, v = s["t"][f["scan"][j]], r[f["scan"][j]]
    tf = f["stamp"][j] / 1e9
    # move the truth from the lidar time to the frame time (under 20 ms) with the local speed
    g = np.gradient(v, t)
    g[np.abs(g) > 3] = 0
    keep = np.gradient(t) < .16
    return f, j, v + np.where(keep, g, 0) * (tf - t), tf


def second_difference(e, t):
    """Acceleration from three samples about 0.1 s apart. NaN across gaps."""
    a = np.full(len(e), np.nan)
    h = (t[2:] - t[:-2]) / 2
    a[1:-1] = np.where((h < .13) & (np.abs(t[1:-1] - (t[2:] + t[:-2]) / 2) < .03), (e[2:] - 2 * e[1:-1] + e[:-2]) / h ** 2, np.nan)
    return a


def lag(pt, pr, t, r, use):
    """Lag in ms: how much of the error follows the speed of the person. Shifts the result by the estimate and repeats until it settles."""
    ok = np.isfinite(pr)
    if ok.sum() < 50 or np.nanstd(pr) < .01:
        return np.nan
    q, g, h = pt[ok], pr[ok], np.full(len(t), np.nan)
    h[1:-1] = np.where(t[2:] - t[:-2] < .25, (r[2:] - r[:-2]) / (t[2:] - t[:-2]), np.nan)
    h[np.abs(h) > 3] = np.nan

    def slow(x):  # 2 s mean of the samples in use
        good = np.isfinite(x)
        total, count = np.r_[0, np.cumsum(np.where(good, x, 0))], np.r_[0, np.cumsum(good)]
        a, b = np.searchsorted(t, t - 1), np.searchsorted(t, t + 1)
        return (total[b] - total[a]) / np.maximum(count[b] - count[a], 1)

    est = 0.0
    for _ in range(12):
        at = t + est
        i = np.clip(np.searchsorted(q, at), 1, len(q) - 1)
        e = np.where(use & np.isfinite(h) & (q[i] - q[i - 1] < .12), np.interp(at, q, g) - r, np.nan)
        e = e - slow(e)
        k = np.isfinite(e)
        if k.sum() < 50:
            return np.nan
        v = (h - slow(np.where(k, h, np.nan)))[k]
        w = 1 / np.maximum(1, np.abs(e[k]) / (2.5 * np.median(np.abs(e[k])) + 1e-6))  # large errors count less
        step = -(w * e[k] * v).sum() / (w * v * v).sum()
        est = float(np.clip(est + step, -.5, .5))
        if abs(step) < .0005:
            break
    return est * 1000


def score(stamp, rng, role="test", keep=None):
    f, j, r, t = truth()
    pos = {int(x): i for i, x in enumerate(stamp)}
    p = np.array([rng[pos[int(x)]] if int(x) in pos else np.nan for x in f["stamp"][j]])
    e, use = p - r, f["scored"][j] & (f["role"][j] == role)
    if keep is not None:
        use &= keep[j]
    a = second_difference(e, t)
    piece = (f["t"][j] // 2).astype(int)
    rand, rows = np.random.default_rng(0), {}
    for lo, hi in BINS:
        k = use & (r >= lo) & (r < hi)
        if k.sum() < 20:
            continue
        ids = np.unique(piece[k])
        idx = [np.flatnonzero(k & (piece == i)) for i in ids]
        med = lambda x: np.nanmedian(np.abs(x)) * 100 if np.isfinite(x).any() else np.nan
        rms = lambda x: np.sqrt(np.nanmean(np.clip(x, -50, 50) ** 2)) if np.isfinite(x).any() else np.nan
        boot = [np.concatenate([idx[i] for i in rand.integers(len(idx), size=len(idx))]) for _ in range(500)]
        ci = lambda fn, x: np.nanpercentile([fn(x[b]) for b in boot], [2.5, 97.5]).round(2).tolist()
        rows[f"{lo}-{hi}"] = dict(n=int(k.sum()), pieces=len(ids), error=round(med(e[k]), 2), error_ci=ci(med, e),
                                  bias=round(float(np.nanmedian(e[k])) * 100, 2) if np.isfinite(e[k]).any() else None,
                                  accel=round(float(rms(a[k])), 2), accel_ci=ci(rms, a), missing=round(float(np.isnan(e[k]).mean()), 3))
    order = np.argsort(stamp)
    return dict(role=role, lag_ms=round(float(lag(np.asarray(stamp)[order] / 1e9, np.asarray(rng)[order], t, r, use)), 1), ranges=rows)


def jitter(stamp, root):
    """Mean size of the third difference of the pelvis in the world, in 10 m/s3. The odometry removes the camera's motion."""
    from scipy.spatial.transform import Rotation as Rot, Slerp
    o = np.array([x[:8] for x in json.load(open(FRAMES / "meta.json"))["odom"]])
    o = o[np.r_[True, np.diff(o[:, 0]) > 0]]
    t = np.clip(np.asarray(stamp) / 1e9, o[0, 0], o[-1, 0])
    # base_link -> color camera: 2.86 degrees about y, then the optical axes (from /tf_static)
    tilt = Rot.from_quat([0, .0249974, 0, .9996875])
    cam = tilt * Rot.from_quat([.5, -.5, .5, -.5])
    base = cam.apply(root) + tilt.apply([-.01, .06, 0]) + [0, 0, .015]
    w = Slerp(o[:, 0], Rot.from_quat(o[:, 4:8]))(t).apply(base) + np.stack([np.interp(t, o[:, 0], o[:, i]) for i in (1, 2, 3)], 1)
    dt = np.diff(t)
    d3 = np.linalg.norm(np.diff(w, 3, axis=0), axis=1) / np.median(dt) ** 3
    ok = np.stack([dt[2:], dt[1:-1], dt[:-2]]).max(0) < .05
    return round(float(np.nanmean(d3[ok])) / 10, 1)


def self_test():
    """Feeds results with known faults through the scorer."""
    f, j, r, t = truth()
    st, T = f["stamp"], f["stamp"] / 1e9
    gap = np.abs(t[np.clip(np.searchsorted(t, T), 0, len(t) - 1)] - T) > .3
    clean = np.where(gap, np.nan, np.interp(T, t, r))
    late = lambda s: np.interp(T - s, T[~gap], clean[~gap])
    rand = np.random.default_rng(1)
    flat = np.full(len(T), np.nanmedian(r[f["scored"][j] & (f["role"][j] == "dev")]))
    out = {}
    for name, x in (("truth itself", clean), ("no fault, gaps", np.where(rand.random(len(T)) < .02, np.nan, clean)), ("5 cm too far", clean + .05), ("10% too far", clean * 1.1), ("noise 3 cm", clean + rand.normal(0, .03, len(T))),
                    ("100 ms late", late(.1)), ("33 ms late", late(.0333)), ("constant (D4)", flat)):
        out[name] = s = score(st, x, "test")
        a = s["ranges"]["0.5-9"]
        print(f"{name:16s} error {a['error']:6.2f} {a['error_ci']}  bias {a['bias']:7.2f}  accel {a['accel']:6.2f} {a['accel_ci']}  lag {s['lag_ms']:6.1f} ms  missing {a['missing']}")
    g = lambda n, k="error": out[n]["ranges"]["0.5-9"][k]
    assert g("truth itself") < 1 and abs(out["truth itself"]["lag_ms"]) < 10
    assert abs(g("5 cm too far", "bias") - 5) < .5 and abs(g("5 cm too far", "accel") - g("truth itself", "accel")) < .2
    assert g("noise 3 cm", "accel") > 5
    assert abs(out["100 ms late"]["lag_ms"] - 100) < 15 and abs(out["33 ms late"]["lag_ms"] - 33) < 15
    use = f["scored"][j] & (f["role"][j] == "test")
    for cm in (3, 10):
        shifts = [lag(T, late(.05) + rand.normal(0, cm / 100, len(T)), t, r, use) for _ in range(20)]
        print(f"50 ms late with {cm} cm noise: lag {np.mean(shifts):.1f} ms, spread {np.std(shifts):.1f} ms")
        assert abs(np.mean(shifts) - 50) < 10
    # a sphere-like body in front of the camera: the front must be found, not the centre
    p = rand.normal(size=(20000, 3))
    ball = p / np.linalg.norm(p, axis=1, keepdims=True) * .15 + [0, 0, 2]
    x, y = np.meshgrid(np.linspace(-.03, .03, 5), np.linspace(-.03, .03, 5))
    assert abs(surface_range(ball, np.stack([x.ravel(), y.ravel(), np.full(25, 1.85)], 1)) - 1.85) < .01
    print("self-test passed")


if __name__ == "__main__":
    if sys.argv[1] == "--self-test":
        self_test()
    else:
        z = np.load(sys.argv[1])
        res = score(z["stamp"], z["range"], sys.argv[2] if len(sys.argv) > 2 else "dev")
        if "root" in z:
            res["jitter"] = jitter(z["stamp"], z["root"])
        print(json.dumps(res, indent=1))
