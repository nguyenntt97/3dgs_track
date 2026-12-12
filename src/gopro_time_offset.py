#!/usr/bin/env python3
"""Measure the GoPro time offset (and residual misalignment) against the Quest poses.

For sampled frames, the Quest-left photo is warped into the GoPro view through the TSDF mesh depth, and dense
optical flow (DIS) between the warped and the real GoPro image gives the remaining image shift. The GoPro pose is
re-interpolated at (chirp-sync time + offset) for every candidate offset; the offset with the smallest shift is the
one to pass to quest_to_radegs.py --gopro-time-offset-ms. Quest-right from Quest-left is reported as a baseline
(same pipeline, no GoPro in the loop).

Example (oic_5f_ais/seq1: best +100 ms, |shift| p50 17.3 -> 6.7 px at 1352x760):
  python src/gopro_time_offset.py --prepared data/processed/oic_5f_ais_seq1_quest \
      --recording data/input/oic_5f_ais/quest/seq1 --offsets 0 50 80 100 120 150
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quest_to_radegs import (OPENCV_TO_OPENGL, LeftTrajectory, gopro_undistort_maps,  # noqa: E402
                             gopro_unix_ms)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "ispace" / "scripts" / "extrinsic"))
import quest_io  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--extrinsic", type=Path, default=ROOT / "config" / "extrinsic_ba.json")
    ap.add_argument("--gopro-calib", type=Path,
                    default=ROOT / "third_party" / "ispace" / "config" / "gopro" / "gopro_quest3_2704x1520.json")
    ap.add_argument("--offsets", type=float, nargs="+", default=[-100, -50, 0, 50, 80, 100, 120, 150])
    ap.add_argument("--n", type=int, default=60, help="Sampled frames")
    a = ap.parse_args()

    tf = json.loads((a.prepared / "transforms.json").read_text())
    frames = {Path(f["file_path"]).stem: f for f in tf["frames"]}
    left = sorted((int(k[5:]), f) for k, f in frames.items() if k.startswith("left_"))
    right = sorted((int(k[6:]), f) for k, f in frames.items() if k.startswith("right_"))
    traj = LeftTrajectory([t for t, _ in left], [np.asarray(f["transform_matrix"]) @ OPENCV_TO_OPENGL for _, f in left])

    mesh = o3d.io.read_triangle_mesh(str(a.prepared / "tsdf_mesh.ply"))
    mesh.transform(np.asarray(tf["world_from_colmap"]))  # mesh is written before the world shift
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    cal = json.loads(a.gopro_calib.read_text())
    K = np.asarray(cal["intrinsic"]["doubles"]).reshape(3, 3)
    dist = np.asarray(cal["distortion"]["doubles"])
    gp = quest_io.load_synced_gopro(a.recording)
    meta = json.loads((a.recording / "gopro_synced_timestamps.json").read_text())
    sync = json.loads((a.recording / "gopro_sync.json").read_text())
    Wo, Ho = gp.width // 2, gp.height // 2
    Kg, mx, my = gopro_undistort_maps(K, dist, (gp.width, gp.height), (Wo, Ho))
    T_L_G = np.asarray(json.loads(a.extrinsic.read_text())["T_quest_left_from_gopro"])
    slot = {t: i for i, t in enumerate(gp.timestamps)}

    def Kq(f):  # Quest image re-centred like quest_to_radegs.py
        return np.array([[f["fl_x"], 0, (f["w"] - 1) / 2], [0, f["fl_y"], (f["h"] - 1) / 2], [0, 0, 1]]), \
            np.array([[1, 0, (f["w"] - 1) / 2 - f["cx"]], [0, 1, (f["h"] - 1) / 2 - f["cy"]]], np.float64)

    def quest_img(f):
        img = cv2.imread(str(a.prepared / f["file_path"]))
        return cv2.warpAffine(img, Kq(f)[1], (f["w"], f["h"]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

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

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    clahe = cv2.createCLAHE(2.0, (8, 8))

    def shift(syn, real):
        m = cv2.erode((syn.sum(-1) > 0).astype(np.uint8), np.ones((15, 15))) > 0
        if m.mean() < 0.2:
            return None
        g1, g2 = (clahe.apply(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)) for x in (syn, real))
        fl = dis.calc(g1, g2, None)
        m &= np.abs(cv2.Laplacian(g2, cv2.CV_32F, ksize=3)) > 20  # textured pixels only
        return np.median(fl[..., 0][m]), np.median(fl[..., 1][m])

    def report(label, s):
        s = np.asarray([x for x in s if x is not None])
        mag = np.hypot(*s.T)
        print(f"{label}: |shift| p50 {np.median(mag):5.1f} p90 {np.percentile(mag, 90):5.1f} px, "
              f"bias ({np.median(s[:, 0]):+.1f}, {np.median(s[:, 1]):+.1f}) px, n={len(s)}", flush=True)
        return np.median(mag)

    sel = [left[i] for i in np.linspace(20, len(left) - 21, a.n).astype(int)]
    rts = np.array([t for t, _ in right])
    base = []
    for t, f in sel:
        tr, fr = right[int(np.argmin(np.abs(rts - t)))]
        K_r, K_l = Kq(fr)[0], Kq(f)[0]
        base.append(shift(warp(quest_img(f), K_l, np.asarray(f["transform_matrix"]) @ OPENCV_TO_OPENGL, K_r,
                               np.asarray(fr["transform_matrix"]) @ OPENCV_TO_OPENGL, fr["w"], fr["h"]),
                          quest_img(fr)))
    report("baseline quest right<-left", base)

    srcs = [(t, f, quest_img(f), cv2.remap(gp.bgr(slot[t]), mx, my, cv2.INTER_LINEAR)) for t, f in sel if t in slot]
    best = None
    for off in a.offsets:
        s = []
        for t, f, qimg, gimg in srcs:
            tg = gopro_unix_ms(gp.gopro_frame_indices[slot[t]], float(meta["gopro_fps"]), meta, sync) + off
            if tg not in traj:
                continue
            s.append(shift(warp(qimg, Kq(f)[0], np.asarray(f["transform_matrix"]) @ OPENCV_TO_OPENGL,
                                Kg, traj(tg) @ T_L_G, Wo, Ho), gimg))
        p50 = report(f"gopro offset {off:+6.0f} ms", s)
        best = min(best or (p50, off), (p50, off))
    print(f"best offset: {best[1]:+.0f} ms")


if __name__ == "__main__":
    main()
