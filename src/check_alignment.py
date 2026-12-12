#!/usr/bin/env python3
"""Overlay TSDF-mesh depth edges on dataset images to check pose alignment.

Ray-casts <prepared>/tsdf_mesh.ply (same world as the COLMAP model written by quest_to_radegs.py) from each
selected camera and draws depth/normal discontinuities in red over the photo. Well-aligned poses put the red
lines on the image edges (door frames, desk edges, floor markings at wall junctions).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation


def read_model(model_dir: Path):
    cams = {}
    for line in (model_dir / "cameras.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cid, _, w, h, fx, fy, cx, cy = line.split()
        cams[int(cid)] = (int(w), int(h), np.array([[float(fx), 0, float(cx)], [0, float(fy), float(cy)], [0, 0, 1]]))
    imgs = []
    lines = [l for l in (model_dir / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for line in lines[::2]:
        e = line.split()
        qw, qx, qy, qz, tx, ty, tz = map(float, e[1:8])
        w2c = np.eye(4)
        w2c[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        w2c[:3, 3] = [tx, ty, tz]
        imgs.append((e[9], int(e[8]), w2c))
    return cams, imgs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True, help="quest_to_radegs.py output")
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", nargs="+", default=["gopro", "left"])
    ap.add_argument("--transforms", type=Path, help="prepare_dataset transforms.json (mesh is in its COLMAP frame)")
    ap.add_argument("--n", type=int, default=6, help="Frames per prefix, evenly spaced")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    cams, imgs = read_model(a.dataset / "sparse" / "0")
    scene = o3d.t.geometry.RaycastingScene()
    mesh = o3d.io.read_triangle_mesh(str(a.mesh))
    if a.transforms:  # tsdf_mesh.ply is written before prepare_dataset's world_from_colmap shift/rotation
        import json
        mesh.transform(np.asarray(json.loads(a.transforms.read_text())["world_from_colmap"]))
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    for prefix in a.prefix:
        sel = [im for im in imgs if im[0].startswith(prefix + "_")]
        for name, cid, w2c in [sel[i] for i in np.linspace(0, len(sel) - 1, a.n).astype(int)]:
            w, h, K = cams[cid]
            rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
                o3d.core.Tensor(K), o3d.core.Tensor(w2c), w, h)
            hit = scene.cast_rays(rays)
            depth = hit["t_hit"].numpy()
            nrm = cv2.GaussianBlur(hit["primitive_normals"].numpy().astype(np.float32), (0, 0), 2.0)
            valid = np.isfinite(depth)
            d = np.where(valid, depth, 0).astype(np.float32)
            # relative depth jumps + normal changes -> geometric edges
            dl = np.log(np.maximum(d, 1e-3))
            gd = np.hypot(cv2.Sobel(dl, cv2.CV_32F, 1, 0), cv2.Sobel(dl, cv2.CV_32F, 0, 1))
            gn = sum(np.hypot(cv2.Sobel(nrm[..., k].astype(np.float32), cv2.CV_32F, 1, 0),
                              cv2.Sobel(nrm[..., k].astype(np.float32), cv2.CV_32F, 0, 1)) for k in range(3))
            edges = ((gd > 0.3) | (gn > 1.5)) & valid
            img = cv2.imread(str(a.dataset / "images" / name))
            ov = img.copy()
            ov[edges] = (0, 0, 255)
            cv2.imwrite(str(a.out / f"{Path(name).stem}.jpg"), np.hstack([img, ov]))
            print(f"{name}: mesh hit {valid.mean():.0%}")


if __name__ == "__main__":
    main()
