#!/usr/bin/env python3
"""Image-based check of a RaDe-GS dataset's poses, independent of any bundle adjustment.

For sampled target images (GoPro, and Quest-right as a baseline) the nearest-in-time Quest-left image is warped
into the target view through the TSDF mesh (depth rendered from the target pose), and DIS optical flow between
warped and real image measures what is left. Reported per stream: the median over frames of the per-frame median
flow magnitude on textured pixels (so zoom / rotation errors count, not only a mean shift) and of the mean shift.

  python src/eval_alignment.py --prepared data/processed/X_quest --datasets A_radegs B/dataset ... [--max-time-s 20]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from ba_common import read_dataset, slot_ts, stream_of


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--datasets", type=Path, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--max-time-s", type=float, default=None)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    tf = json.loads((a.prepared / "transforms.json").read_text())
    mesh = o3d.io.read_triangle_mesh(str(a.prepared / "tsdf_mesh.ply"))
    mesh.transform(np.asarray(tf["world_from_colmap"]))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    clahe = cv2.createCLAHE(2.0, (8, 8))

    def warp(src_img, src_K, src_c2w, dst_K, dst_c2w, w, h):
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(dst_K), o3d.core.Tensor(np.linalg.inv(dst_c2w)), w, h)
        t = scene.cast_rays(rays)["t_hit"].numpy()
        r = rays.numpy()
        with np.errstate(invalid="ignore"):
            X = r[..., :3] + r[..., 3:] * t[..., None]
            w2s = np.linalg.inv(src_c2w)
            uv = (X @ w2s[:3, :3].T + w2s[:3, 3]) @ src_K.T
            u, v = uv[..., 0] / uv[..., 2], uv[..., 1] / uv[..., 2]
        bad = ~np.isfinite(t) | ~(uv[..., 2] > 0)
        u[bad] = v[bad] = -1
        return cv2.remap(src_img, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)

    def flow_stats(syn, real):
        m = cv2.erode((syn.sum(-1) > 0).astype(np.uint8), np.ones((15, 15))) > 0
        if m.mean() < 0.2:
            return None
        g1, g2 = (clahe.apply(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)) for x in (syn, real))
        fl = dis.calc(g1, g2, None)
        m &= np.abs(cv2.Laplacian(g2, cv2.CV_32F, ksize=3)) > 20
        fx, fy = fl[..., 0][m], fl[..., 1][m]
        return np.median(np.hypot(fx, fy)), np.hypot(np.median(fx), np.median(fy))

    results = {}
    targets = None
    for ds in a.datasets:
        cams, images = read_dataset(ds)
        by_name = {im["name"]: im for im in images}
        if targets is None:  # same sampled frames for every dataset
            t0 = min(slot_ts(n) for n in by_name)
            ok = lambda n: a.max_time_s is None or slot_ts(n) - t0 <= 1000 * a.max_time_s  # noqa: E731
            targets = {}
            for s in ("gopro", "right"):
                names = sorted((n for n in by_name if stream_of(n) == s and ok(n)), key=slot_ts)
                targets[s] = [names[i] for i in np.linspace(5, len(names) - 6, min(a.n, len(names) - 10)).astype(int)]
        lefts = sorted((n for n in by_name if stream_of(n) == "left"), key=slot_ts)
        lt = np.array([slot_ts(n) for n in lefts])
        res = {}
        for s, names in targets.items():
            vals = []
            for n in names:
                if n not in by_name:
                    continue
                ln = lefts[int(np.argmin(np.abs(lt - slot_ts(n))))]
                src, dst = by_name[ln], by_name[n]
                cs, cd = cams[src["cam"]], cams[dst["cam"]]
                simg = cv2.imread(str(ds / "images" / ln))
                dimg = cv2.imread(str(ds / "images" / n))
                syn = warp(simg, cs["K"], src["c2w"], cd["K"], dst["c2w"], cd["w"], cd["h"])
                v = flow_stats(syn, dimg)
                if v is not None:
                    vals.append(v)
            v = np.array(vals)
            res[s] = dict(n=len(v), flow_mag_p50=float(np.median(v[:, 0])), flow_mag_p90=float(np.percentile(v[:, 0], 90)),
                          shift_p50=float(np.median(v[:, 1])), shift_p90=float(np.percentile(v[:, 1], 90)))
            print(f"{str(ds):70s} {s:6s} |flow| p50 {res[s]['flow_mag_p50']:5.2f} p90 {res[s]['flow_mag_p90']:5.2f} px; "
                  f"shift p50 {res[s]['shift_p50']:5.2f} p90 {res[s]['shift_p90']:5.2f} px (n={len(v)})", flush=True)
        results[str(ds)] = res
    if a.json:
        a.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
