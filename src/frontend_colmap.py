#!/usr/bin/env python3
"""COLMAP front-end for the Quest + GoPro bundle adjustment (pycolmap 4.2, GPU SIFT).

  1. SIFT features (GPU) with the dataset's fixed pinhole intrinsics, one camera per stream.
  2. Matching + geometric verification on pairs chosen from timing and the prior poses
     (sequential per stream, cross-stream by time, loop closures by prior position/heading).
  3. Track building + triangulation with COLMAP's triangulator, poses held at the priors
     (Quest tracking; GoPro = Quest-left at the synced time x cube extrinsic). Reprojection
     thresholds are loose so GoPro observations survive the prior pose error; ba_sync.py
     refines poses, timing and extrinsics and rejects outliers.
  4. Export tracks (see ba_common.py) for ba_sync.py.

Run in the dn-splatter env (pycolmap-cuda12 4.2.1):
  python src/frontend_colmap.py --dataset data/processed/X_radegs --out data/processed/X_ba/colmap
Note: the pip wheels are built without ONNX, so ALIKED / LightGlue are unavailable; SIFT is used.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pycolmap

from ba_common import pair_candidates, read_dataset, save_tracks, select_images, stream_of


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="RaDe-GS dataset (images + prior poses)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quest-interval", type=int, default=1)
    ap.add_argument("--gopro-interval", type=int, default=1)
    ap.add_argument("--max-time-s", type=float, default=None, help="only the first N seconds (debugging)")
    ap.add_argument("--max-features", type=int, default=8192)
    ap.add_argument("--seq-overlap", type=int, default=5)
    ap.add_argument("--cross-dt-ms", type=float, default=250)
    ap.add_argument("--loop-k", type=int, default=5)
    ap.add_argument("--max-reproj-px", type=float, default=10.0,
                    help="triangulation/filter reprojection threshold (loose: GoPro priors are off by ~6-40 px)")
    ap.add_argument("--force", action="store_true", help="redo feature extraction and matching")
    return ap.parse_args()


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    img_dir = a.dataset / "images"
    db_path = a.out / "database.db"
    cams, images = read_dataset(a.dataset)
    images = select_images(images, a.quest_interval, a.gopro_interval, a.max_time_s)
    by_name = {im["name"]: im for im in images}
    print(f"[colmap] {len(images)} images: " + ", ".join(
        f"{s} {sum(stream_of(n) == s for n in by_name)}" for s in ("left", "right", "gopro")))

    # 1. features, one fixed PINHOLE camera per stream (COLMAP principal point = OpenCV + 0.5)
    if a.force and db_path.exists():
        db_path.unlink()
    if not db_path.exists():
        t0 = time.time()
        for cid, cam in cams.items():
            names = sorted(n for n, im in by_name.items() if im["cam"] == cid)
            if not names:
                continue
            K = cam["K"]
            ro = pycolmap.ImageReaderOptions()
            ro.camera_model = "PINHOLE"
            ro.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2] + 0.5},{K[1, 2] + 0.5}"
            eo = pycolmap.FeatureExtractionOptions()
            eo.sift.max_num_features = a.max_features
            pycolmap.extract_features(db_path, img_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                                      reader_options=ro, extraction_options=eo)
        print(f"[colmap] features: {time.time() - t0:.0f} s")

        # 2. pairs + matching
        pairs, n_loop = pair_candidates(images, seq_overlap=a.seq_overlap, cross_dt_ms=a.cross_dt_ms, loop_k=a.loop_k)
        names = [im["name"] for im in images]
        (a.out / "pairs.txt").write_text("\n".join(f"{names[i]} {names[j]}" for i, j in pairs) + "\n")
        print(f"[colmap] {len(pairs)} pairs ({n_loop} loop/covisibility)")
        t0 = time.time()
        mo = pycolmap.FeatureMatchingOptions()
        po = pycolmap.ImportedPairingOptions()
        po.match_list_path = a.out / "pairs.txt"
        pycolmap.match_image_pairs(db_path, mo, po)
        print(f"[colmap] matching: {time.time() - t0:.0f} s")

    # 3. reconstruction with prior poses, then triangulate
    db = pycolmap.Database.open(db_path)
    rec = pycolmap.Reconstruction()
    for cam in db.read_all_cameras():
        rec.add_camera(cam)
    for rig in db.read_all_rigs():
        rec.add_rig(rig)
    db_images = {im.image_id: im for im in db.read_all_images()}
    for fr in db.read_all_frames():
        (dtype, sensor_id, data_id), = [(d.sensor_id.type, d.sensor_id.id, d.id) for d in fr.data_ids]
        name = db_images[data_id].name
        w2c = np.linalg.inv(by_name[name]["c2w"])
        fr.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(w2c[:3, :3]), w2c[:3, 3])
        rec.add_frame(fr)
    for im in db_images.values():
        rec.add_image(im)
    for fr_id in list(rec.frames):
        rec.register_frame(fr_id)
    db.close()

    opts = pycolmap.IncrementalPipelineOptions()
    tri = opts.triangulation
    tri.complete_max_reproj_error = a.max_reproj_px
    tri.merge_max_reproj_error = a.max_reproj_px
    opts.mapper.filter_max_reproj_error = a.max_reproj_px
    t0 = time.time()
    rec = pycolmap.triangulate_points(rec, db_path, img_dir, a.out / "sparse", options=opts)
    print(f"[colmap] triangulation: {time.time() - t0:.0f} s; {rec.summary()}")

    # 4. export tracks (OpenCV pixel convention)
    names = sorted(im.name for im in rec.images.values())
    name_idx = {n: i for i, n in enumerate(names)}
    obs_img, obs_uv, obs_pt, pts = [], [], [], []
    for pid, p in rec.points3D.items():
        k = len(pts)
        pts.append(p.xyz)
        for el in p.track.elements:
            im = rec.images[el.image_id]
            obs_img.append(name_idx[im.name])
            obs_uv.append(im.points2D[el.point2D_idx].xy - 0.5)
            obs_pt.append(k)
    save_tracks(a.out / "tracks.npz", names, obs_img, obs_uv, obs_pt, pts)
    obs_img = np.asarray(obs_img)
    for s in ("left", "right", "gopro"):
        m = np.array([stream_of(names[i]) == s for i in obs_img])
        print(f"[colmap] {s}: {m.sum()} observations")
    print(f"[colmap] {len(pts)} points, {len(obs_img)} observations -> {a.out / 'tracks.npz'}")


if __name__ == "__main__":
    main()
