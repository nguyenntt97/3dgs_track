#!/usr/bin/env python3
"""Why do well-seen surfaces look wrong from low down?  python diagnose.py ROOM MODEL_DIR ITERATION   (no training, about a minute)

1. View-dependent colour: scores the model again with fewer spherical-harmonic degrees. Degree 0 has one colour per Gaussian.
2. Stray Gaussians: compares the model's depth with the mesh, and reports how much of the squared error lies on pixels where the model is
   clearly in front of the surface or clearly behind it (more than 5% of the distance and more than 5 cm).
   The mesh lacks some surfaces, such as a white tabletop. Places that disputed.py of geometry_pipeline marks as mesh errors are left out, if that
   file exists for the room.
Both use the held-out photos, so this explains results. It must not be used to choose settings.
"""

import sys

import numpy as np
import open3d as o3d
import torch

from common import DATA, load, nvs, photo, views

room, m, it = sys.argv[1:4]
g = load(f"{m}/point_cloud/iteration_{it}/point_cloud.ply")
mesh = o3d.t.io.read_triangle_mesh(str(DATA / "eyeful" / room / "mesh.obj"))
sc = o3d.t.geometry.RaycastingScene()
sc.add_triangles(o3d.core.Tensor(mesh.vertex.positions.numpy().astype(np.float32)), o3d.core.Tensor(mesh.triangle.indices.numpy().astype(np.uint32)))
labels = np.load(DATA / "scenes" / room / "labels.npz")
f = DATA.parent / "geometry_pipeline/reference" / f"disputed_{room}.npz"
disputed = dict(np.load(f)) if f.exists() else None
print("mesh errors", "left out" if disputed else "NOT left out")


def mesh_depth(v, s=4):
    c = np.array(v["c2w"])
    x, y = np.meshgrid(np.arange(s / 2, v["w"], s), np.arange(s / 2, v["h"], s))
    d = np.stack([(x - v["w"] / 2) / v["fx"], (y - v["h"] / 2) / v["fy"], np.ones_like(x)], -1) @ c[:3, :3].T
    r = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(c[:3, 3], d.shape), d], -1).astype(np.float32)))
    return np.kron(r["t_hit"].numpy(), np.ones((s, s), np.float32))[: v["h"], : v["w"]]


for role in ("test_low", "test_high"):
    psnr, err, px = {k: [] for k in range(4)}, dict(front=0.0, behind=0.0, agrees=0.0), dict(front=0, behind=0, agrees=0)
    for n, v in views(room, role).items():
        gt = torch.tensor(photo(room, n), device="cuda").permute(2, 0, 1).float() / 255
        cam = nvs.Cam(v["w"], v["h"], v["fx"], np.array(v["c2w"]))
        for k in range(4):
            g.active_sh_degree = k
            with torch.no_grad():
                o = nvs.render(cam, g, nvs.Pipe, nvs.BG, 0.0, require_depth=k == 3)
                x = nvs.color_fit((o["render"].clamp(0, 1) * 255).round() / 255, gt).clamp(0, 1)
            se = ((x - gt) ** 2).mean(0)
            psnr[k].append(-10 * np.log10(se.mean().item()))
        z, t, se = o["median_depth"].squeeze().cpu().numpy(), mesh_depth(v), se.cpu().numpy()
        seen = (np.kron(labels[n], np.ones((4, 4), np.uint8))[: v["h"], : v["w"]] == 2) & np.isfinite(t)
        if disputed:
            seen &= ~np.kron(disputed[n], np.ones((4, 4), bool))[: v["h"], : v["w"]]
        tol = np.maximum(0.05, 0.05 * np.where(np.isfinite(t), t, 0))
        for k, q in dict(front=z < t - tol, behind=z > t + tol, agrees=np.abs(z - t) <= tol).items():
            err[k] += float(se[seen & q].sum())
            px[k] += int((seen & q).sum())
    print(room, role, "PSNR by colour degree 0-3:", [round(float(np.mean(psnr[k])), 2) for k in range(4)])
    for k in err:
        print(f"   seen pixels, model {k:7s} pixels {px[k] / sum(px.values()):6.1%}  squared error {err[k] / sum(err.values()):6.1%}  {-10 * np.log10(err[k] / max(px[k], 1)):.2f} dB")
