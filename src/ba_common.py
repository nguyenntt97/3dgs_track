"""Shared helpers for the Quest + GoPro bundle adjustment (front-ends and ba_sync.py).

Conventions
  * Poses are camera-to-world, OpenCV camera axes, in the prepare_dataset.py world (metres, Z up).
  * Pixel coordinates use the OpenCV convention (integer = pixel centre), matching the RaDe-GS
    dataset's cameras.txt (cx = (W-1)/2). COLMAP keypoints (pixel centre = +0.5) are shifted on export.

Track file (written by frontend_colmap.py / frontend_vggt.py, read by ba_sync.py), npz:
  image_names (M,) str     images referenced by obs_img
  obs_img     (K,) int32   index into image_names
  obs_uv      (K,2) float  pixel coordinates (OpenCV convention)
  obs_pt      (K,) int32   point index
  points      (P,3) float  initial world positions
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])
STREAMS = ("left", "right", "gopro")


def stream_of(name: str) -> str:
    return name.split("_")[0]


def slot_ts(name: str) -> int:
    return int(Path(name).stem.split("_")[1])


def read_dataset(dataset: Path):
    """RaDe-GS COLMAP text model -> (cams {id: dict}, images [dict(name, cam, c2w)])."""
    cams = {}
    for line in (dataset / "sparse/0/cameras.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cid, model, w, h, *params = line.split()
        assert model == "PINHOLE"
        fx, fy, cx, cy = map(float, params)
        cams[int(cid)] = dict(w=int(w), h=int(h), K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
    images = []
    lines = [l for l in (dataset / "sparse/0/images.txt").read_text().splitlines() if not l.startswith("#")]
    for l in lines:
        e = l.split()
        if len(e) != 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, e[1:8])
        w2c = np.eye(4)
        w2c[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        w2c[:3, 3] = [tx, ty, tz]
        images.append(dict(name=e[9], cam=int(e[8]), c2w=np.linalg.inv(w2c)))
    return cams, images


def write_images_txt(path: Path, images):
    """images: list of (name, cam_id, c2w)."""
    with open(path, "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for iid, (name, cid, c2w) in enumerate(images, start=1):
            w2c = np.linalg.inv(c2w)
            qx, qy, qz, qw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
            vals = (qw, qx, qy, qz, *w2c[:3, 3])
            f.write(f"{iid} {' '.join(f'{x:.10f}' for x in vals)} {cid} {name}\n\n")


def gopro_raw_times_ms(recording: Path) -> dict[int, float]:
    """slot timestamp (Quest-left ms, as in gopro_<slot>.png) -> GoPro capture time from the chirp sync alone (no offset)."""
    sys.path.insert(0, str(ROOT / "third_party" / "ispace" / "scripts" / "extrinsic"))
    import quest_io
    from quest_to_radegs import gopro_unix_ms

    gp = quest_io.load_synced_gopro(recording)
    meta = json.loads((recording / "gopro_synced_timestamps.json").read_text())
    sync = json.loads((recording / "gopro_sync.json").read_text())
    fps = float(meta["gopro_fps"])
    return {int(ts): gopro_unix_ms(gp.gopro_frame_indices[i], fps, meta, sync)
            for i, ts in enumerate(gp.timestamps) if gp.has_frame(i)}


def load_tracks(path: Path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def save_tracks(path: Path, image_names, obs_img, obs_uv, obs_pt, points, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, image_names=np.asarray(image_names), obs_img=np.asarray(obs_img, np.int32),
                        obs_uv=np.asarray(obs_uv, np.float64), obs_pt=np.asarray(obs_pt, np.int32),
                        points=np.asarray(points, np.float64), **extra)


def select_images(images, quest_interval: int = 1, gopro_interval: int = 1, max_time_s: float | None = None):
    """Subsample each stream by index (in time order); optionally limit to the first max_time_s seconds."""
    out = []
    t0 = min(slot_ts(im["name"]) for im in images)
    for s in STREAMS:
        ims = sorted((im for im in images if stream_of(im["name"]) == s), key=lambda im: slot_ts(im["name"]))
        step = gopro_interval if s == "gopro" else quest_interval
        ims = ims[::step]
        if max_time_s is not None:
            ims = [im for im in ims if slot_ts(im["name"]) - t0 <= 1000 * max_time_s]
        out += ims
    return out


def pair_candidates(images, seq_overlap=5, cross_dt_ms=250, cross_k=2, loop_k=5, loop_radius=1.5,
                    loop_angle_deg=35.0, loop_min_dt_s=3.0):
    """Image pairs to match, from timing and the prior poses.

    * sequential: each stream with its next seq_overlap frames
    * cross-stream: the cross_k nearest-in-time frames of every other stream within cross_dt_ms
    * loop / covisibility: loop_k nearest prior camera centres within loop_radius whose optical axes differ
      by < loop_angle_deg and which are > loop_min_dt_s apart in time (any stream)
    """
    names = [im["name"] for im in images]
    t = np.array([slot_ts(n) for n in names], np.float64)
    st = np.array([stream_of(n) for n in names])
    C = np.array([im["c2w"][:3, 3] for im in images])
    Z = np.array([im["c2w"][:3, 2] for im in images])
    pairs = set()

    def add(i, j):
        if i != j:
            pairs.add((min(i, j), max(i, j)))

    for s in STREAMS:
        idx = np.where(st == s)[0]
        idx = idx[np.argsort(t[idx])]
        for k in range(len(idx)):
            for o in range(1, seq_overlap + 1):
                if k + o < len(idx):
                    add(idx[k], idx[k + o])
    for s in STREAMS:
        for s2 in STREAMS:
            if s2 <= s:
                continue
            a, b = np.where(st == s)[0], np.where(st == s2)[0]
            b = b[np.argsort(t[b])]
            tb = t[b]
            for i in a:
                k = np.searchsorted(tb, t[i])
                cand = [j for j in range(max(0, k - cross_k), min(len(b), k + cross_k)) if abs(tb[j] - t[i]) <= cross_dt_ms]
                cand = sorted(cand, key=lambda j: abs(tb[j] - t[i]))[:cross_k]
                for j in cand:
                    add(i, b[j])
    from scipy.spatial import cKDTree
    tree = cKDTree(C)
    cos_th = np.cos(np.radians(loop_angle_deg))
    n_loop = 0
    for i in range(len(images)):
        nb = tree.query_ball_point(C[i], loop_radius)
        nb = [j for j in nb if abs(t[j] - t[i]) > 1000 * loop_min_dt_s and Z[i] @ Z[j] > cos_th]
        nb = sorted(nb, key=lambda j: np.linalg.norm(C[j] - C[i]) + 0.5 * (1 - Z[i] @ Z[j]))[:loop_k]
        for j in nb:
            n_loop += (min(i, j), max(i, j)) not in pairs
            add(i, j)
    return sorted(pairs), n_loop
