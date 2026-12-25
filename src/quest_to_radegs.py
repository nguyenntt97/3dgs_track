#!/usr/bin/env python3
"""Quest (+ head-mounted GoPro) recording -> COLMAP text model for RaDe-GS.

Inputs
  --prepared   output of OpenQuestCapture tools/quest_to_3dgs/prepare_dataset.py
               (images/, transforms.json in nerfstudio/OpenGL axes, sparse_pc.ply; metres, Z-up)
  --recording  the Quest recording (gopro_synced_*.{bin,json}, gopro_sync.json), only for --gopro
  --extrinsic  ispace quest_gopro_cube_ba.py result (T_quest_left_from_gopro, OpenCV axes)
  --gopro-calib  GoPro intrinsics (OpenCV 8-coefficient rational model)

Output (--out)
  images/{left,right,gopro}_<unix_ms>.png
  sparse/0/cameras.txt, images.txt, points3D.ply

RaDe-GS builds its projection from the field of view only, i.e. it assumes the principal point sits at the
image centre ((W-1)/2, (H-1)/2). Every image is therefore resampled so that it does: Quest frames get a sub-pixel
shift, GoPro frames are undistorted straight into a centred pinhole camera that is cropped to the valid area.

GoPro poses: c2w_gopro = c2w_questL(t_gopro) @ T_quest_left_from_gopro, where t_gopro is the GoPro frame's own
capture time (from the chirp sync, plus --gopro-time-offset-ms), and c2w_questL is interpolated between the neighbouring Quest-left frames.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "ispace" / "scripts" / "extrinsic"))

OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])  # self-inverse


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recording", type=Path, help="Quest recording dir (needed for --gopro)")
    ap.add_argument("--gopro", action="store_true", help="Add the head-mounted GoPro frames")
    ap.add_argument("--extrinsic", type=Path, default=ROOT / "config" / "extrinsic_ba.json")
    ap.add_argument("--gopro-calib", type=Path,
                    default=ROOT / "third_party" / "ispace" / "config" / "gopro" / "gopro_quest3_2704x1520.json")
    ap.add_argument("--gopro-scale", type=float, default=0.5, help="GoPro output scale (0.5 -> 1352x760)")
    ap.add_argument("--gopro-time-offset-ms", type=float, default=0.0,
                    help="Added to each GoPro frame's chirp-sync time before posing it (measure with gopro_time_offset.py)")
    ap.add_argument("--frame-times", type=Path, default=None,
                    help="preprocess/audit.py timing.json: use the corrected capture time of repeated GoPro frames")
    ap.add_argument("--interval", type=int, default=1, help="Keep every N-th Quest timestamp (all streams)")
    ap.add_argument("--workers", type=int, default=16)
    return ap.parse_args()


# ----------------------------------------------------------------------------- helpers
def centred_quest_image(img: np.ndarray, cx: float, cy: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = np.array([[1.0, 0.0, (w - 1) / 2 - cx], [0.0, 1.0, (h - 1) / 2 - cy]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


def gopro_undistort_maps(K, dist, src_wh, out_wh):
    """Maps into a centred, square-pixel pinhole camera of size out_wh with the widest all-valid FOV."""
    W, H = src_wh
    Wo, Ho = out_wh

    def maps(f):
        Kn = np.array([[f, 0, (Wo - 1) / 2], [0, f, (Ho - 1) / 2], [0, 0, 1]])
        mx, my = cv2.initUndistortRectifyMap(K, dist, None, Kn, (Wo, Ho), cv2.CV_32FC1)
        return Kn, mx, my

    def valid(f):
        _, mx, my = maps(f)
        border = np.concatenate([mx[0], mx[-1], mx[:, 0], mx[:, -1]]), np.concatenate([my[0], my[-1], my[:, 0], my[:, -1]])
        return (border[0].min() >= 0) & (border[0].max() <= W - 1) & (border[1].min() >= 0) & (border[1].max() <= H - 1)

    lo, hi = 0.1 * K[0, 0] * Wo / W, 10.0 * K[0, 0] * Wo / W  # lo: too wide (invalid), hi: valid
    assert valid(hi) and not valid(lo)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if valid(mid) else (mid, hi)
    return maps(hi)


def gopro_unix_ms(frame_index, fps, meta, sync):
    """Quest unix time (ms) of a GoPro video frame, inverting chirp_sync.unix_to_gopro (+ the cache's lag_ms)."""
    s = frame_index / fps + meta["lag_ms"] / 1000.0
    return sync["unix0_ms"] + (s - sync["offset_s"]) / sync["rate"] * 1000.0


class LeftTrajectory:
    """Quest-left camera-to-world (OpenCV axes) interpolated between recorded frames."""

    def __init__(self, ts, c2ws):
        self.ts = np.asarray(ts, np.float64)
        self.c2ws = np.asarray(c2ws)
        self.slerp = Slerp(self.ts, Rotation.from_matrix(self.c2ws[:, :3, :3]))

    def __contains__(self, t):
        return self.ts[0] <= t <= self.ts[-1]

    def __call__(self, t):
        c2w = np.eye(4)
        c2w[:3, :3] = self.slerp([t]).as_matrix()[0]
        c2w[:3, 3] = [np.interp(t, self.ts, self.c2ws[:, k, 3]) for k in range(3)]
        return c2w


def w2c_colmap(c2w_cv: np.ndarray):
    w2c = np.linalg.inv(c2w_cv)
    qx, qy, qz, qw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
    return (qw, qx, qy, qz), w2c[:3, 3]


def write_points_ply(src: Path, dst: Path):
    v = PlyData.read(str(src))["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    names = v.dtype.names
    if "red" in names:
        rgb = np.stack([v["red"], v["green"], v["blue"]], 1)
        rgb = (rgb * 255 if rgb.dtype.kind == "f" else rgb).astype(np.uint8)
    else:
        rgb = np.full_like(xyz, 128, dtype=np.uint8)
    el = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    el["x"], el["y"], el["z"] = xyz.T
    el["nx"] = el["ny"] = el["nz"] = 0
    el["red"], el["green"], el["blue"] = rgb.T
    PlyData([PlyElement.describe(el, "vertex")]).write(str(dst))
    return len(xyz)


# ----------------------------------------------------------------------------- main
def main():
    a = parse_args()
    tf = json.loads((a.prepared / "transforms.json").read_text())
    img_dir = a.out / "images"
    model_dir = a.out / "sparse" / "0"
    img_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Quest frames, grouped by side, sorted by time
    quest = {"left": {}, "right": {}}
    for fr in tf["frames"]:
        side, ts = Path(fr["file_path"]).stem.split("_")
        quest[side][int(ts)] = fr
    left_ts = np.array(sorted(quest["left"]))
    keep_left = set(left_ts[:: a.interval].tolist())
    right_ts = np.array(sorted(quest["right"]))
    keep_right = set(right_ts[:: a.interval].tolist())

    cameras = []  # (id, w, h, f_x, f_y)
    images = []   # (name, cam_id, c2w_cv)
    jobs = []     # callables writing image files

    for cam_id, (side, keep) in enumerate((("left", keep_left), ("right", keep_right)), start=1):
        frs = quest[side]
        f0 = frs[next(iter(sorted(keep)))]
        cameras.append((cam_id, f0["w"], f0["h"], f0["fl_x"], f0["fl_y"]))
        for ts in sorted(keep):
            fr = frs[ts]
            assert (fr["w"], fr["h"], fr["fl_x"], fr["fl_y"]) == (f0["w"], f0["h"], f0["fl_x"], f0["fl_y"])
            name = f"{side}_{ts}.png"
            c2w_cv = np.asarray(fr["transform_matrix"]) @ OPENCV_TO_OPENGL
            images.append((name, cam_id, c2w_cv))

            def job(fr=fr, name=name):
                img = cv2.imread(str(a.prepared / fr["file_path"]), cv2.IMREAD_UNCHANGED)
                cv2.imwrite(str(img_dir / name), centred_quest_image(img, fr["cx"], fr["cy"]))
            jobs.append(job)

    n_gopro = 0
    if a.gopro:
        import quest_io  # ispace reader for gopro_synced_frames.bin

        ext = json.loads(a.extrinsic.read_text())
        T_L_G = np.asarray(ext["T_quest_left_from_gopro"])
        cal = json.loads(a.gopro_calib.read_text())
        K = np.asarray(cal["intrinsic"]["doubles"]).reshape(3, 3)
        dist = np.asarray(cal["distortion"]["doubles"])
        gp = quest_io.load_synced_gopro(a.recording)
        assert (gp.width, gp.height) == (cal["resolution"]["width"], cal["resolution"]["height"])
        meta = json.loads((a.recording / "gopro_synced_timestamps.json").read_text())
        sync = json.loads((a.recording / "gopro_sync.json").read_text())
        fps = float(meta["gopro_fps"])
        Wo, Ho = round(gp.width * a.gopro_scale), round(gp.height * a.gopro_scale)
        Kn, mx, my = gopro_undistort_maps(K, dist, (gp.width, gp.height), (Wo, Ho))
        g_cam = len(cameras) + 1
        cameras.append((g_cam, Wo, Ho, Kn[0, 0], Kn[1, 1]))
        print(f"[GoPro] undistorted {gp.width}x{gp.height} -> {Wo}x{Ho}, f={Kn[0, 0]:.1f} px, "
              f"HFOV {np.degrees(2 * np.arctan(Wo / 2 / Kn[0, 0])):.1f} deg")

        # Quest-left trajectory (OpenCV axes) for interpolation at the GoPro capture times
        traj = LeftTrajectory(left_ts, [np.asarray(quest["left"][t]["transform_matrix"]) @ OPENCV_TO_OPENGL
                                        for t in left_ts])

        fixed = json.loads(a.frame_times.read_text())["frames"] if a.frame_times else None
        dts = []
        for i, ts in enumerate(gp.timestamps):
            if ts not in keep_left or not gp.has_frame(i):
                continue
            # capture time of the GoPro frame actually stored for this slot
            t_g = (fixed[str(ts)]["corrected_ms"] if fixed else gopro_unix_ms(gp.gopro_frame_indices[i], fps, meta, sync))
            t_g += a.gopro_time_offset_ms
            if t_g not in traj:
                continue
            dts.append(t_g - ts)
            name = f"gopro_{ts}.png"
            images.append((name, g_cam, traj(t_g) @ T_L_G))
            n_gopro += 1

            def job(i=i, name=name):
                cv2.imwrite(str(img_dir / name), cv2.remap(gp.bgr(i), mx, my, cv2.INTER_LANCZOS4))
            jobs.append(job)
        dts = np.abs(np.asarray(dts))
        print(f"[GoPro] {n_gopro} frames, time offset {a.gopro_time_offset_ms:+.0f} ms; "
              f"|t_gopro - t_quest| median {np.median(dts):.1f} ms, max {dts.max():.1f} ms")

    with ThreadPoolExecutor(a.workers) as ex:
        list(tqdm(ex.map(lambda j: j(), jobs), total=len(jobs), desc="images"))

    with open(model_dir / "cameras.txt", "w") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for cid, w, h, fx, fy in cameras:
            f.write(f"{cid} PINHOLE {w} {h} {fx:.6f} {fy:.6f} {(w - 1) / 2:.6f} {(h - 1) / 2:.6f}\n")
    with open(model_dir / "images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for iid, (name, cid, c2w) in enumerate(images, start=1):
            q, t = w2c_colmap(c2w)
            f.write(f"{iid} {' '.join(f'{x:.10f}' for x in (*q, *t))} {cid} {name}\n\n")
    n_pts = write_points_ply(a.prepared / "sparse_pc.ply", model_dir / "points3D.ply")
    (a.out / "conversion.json").write_text(json.dumps({
        "prepared": str(a.prepared), "recording": str(a.recording), "extrinsic": str(a.extrinsic) if a.gopro else None,
        "interval": a.interval, "gopro_time_offset_ms": a.gopro_time_offset_ms if a.gopro else None,
        "frame_times": str(a.frame_times) if a.frame_times else None, "n_quest": len(images) - n_gopro, "n_gopro": n_gopro, "n_points": n_pts,
        "world": "metres, Z up (prepare_dataset.py world)", "world_from_colmap": tf.get("world_from_colmap"),
    }, indent=2))
    print(f"[Done] {len(images)} images ({n_gopro} GoPro), {n_pts} points -> {a.out}")


if __name__ == "__main__":
    main()
