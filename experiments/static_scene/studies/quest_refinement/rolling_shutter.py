#!/usr/bin/env python3
"""Rolling-shutter warp for the Quest cameras: where each photo pixel lies in an image rendered from the centre-row pose.

Every row v is exposed at its own time s = readout*(v-cy)/H, so the camera has moved a little. With the camera's velocity
(refined headset trajectory) and the depth of the pixel (rendered by the unrefined Quest-only model, which never saw the
held-out images) the shift is known. It is smooth, so it is stored on a coarse grid. Rendering then samples the
centre-pose image at the shifted positions; the photos stay untouched.

  python rolling_shutter.py --ba data/quest_refinement/ba/RS --depth-ba data/preprocessing_benchmark/ba/Q \
      --depth-model data/preprocessing_benchmark/models/Q_s0 --out data/quest_refinement/rs_grid.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STEP = 8


class Warp:
    """im (3,H,W) rendered at the centre-row pose -> the rolling-shutter photo of image `name`."""

    def __init__(self, path, device="cuda"):
        z = np.load(path)
        self.ix = {Path(str(n)).stem: i for i, n in enumerate(z["names"])}
        self.off = torch.tensor(z["offset"], device=device)
        self.base = None

    def __call__(self, im, name):
        h, w = im.shape[1:]
        if self.base is None:
            v, u = torch.meshgrid(torch.arange(h, device=im.device), torch.arange(w, device=im.device), indexing="ij")
            self.base = torch.stack([u, v], -1).float()
            self.scale = torch.tensor([2 / w, 2 / h], device=im.device)
        o = self.off[self.ix[Path(name).stem]].float().permute(2, 0, 1)[None]
        o = F.interpolate(o, size=(h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        g = (self.base + o + 0.5) * self.scale - 1
        return F.grid_sample(im[None], g[None], mode="bicubic", padding_mode="border", align_corners=False)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ba", type=Path, required=True)
    ap.add_argument("--depth-ba", type=Path, required=True)
    ap.add_argument("--depth-model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path[:0] = [str(HERE), str(ROOT / "experiments/static_scene/studies/preprocessing_benchmark"), str(ROOT / "src")]
    from ba_common import read_dataset, slot_ts, stream_of
    from free_pose_ba import skew, velocities
    from score_nvs import BG, Cam, Pipe
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel

    ba = json.loads((a.ba / "ba_result.json").read_text())
    rho = ba["quest_readout_ms"]
    cams, images = read_dataset(a.depth_ba / "dataset")
    ims = [im for im in images if stream_of(im["name"]) != "gopro"]
    st = np.array([int(stream_of(im["name"]) == "right") for im in ims])
    off = np.array([ba["time_offsets_ms"]["left"], ba["time_offsets_ms"]["right"]])
    t = np.array([slot_ts(im["name"]) for im in ims], float) + off[st]
    om, vel = velocities(np.load(a.ba / "traj_refined.npz"), t, st, np.array(ba["T_quest_left_from_right"]))
    vel = np.einsum("nji,nj->ni", np.stack([im["c2w"][:3, :3] for im in ims]), vel)  # camera frame
    g = GaussianModel(3)
    g.load_ply(str(a.depth_model / "point_cloud/iteration_30000/point_cloud.ply"))
    out = np.zeros((len(ims), 864 // STEP, 864 // STEP, 2), np.float16)
    c = (torch.arange(864 // STEP, device="cuda") + 0.5) * STEP - 0.5
    vv, uu = torch.meshgrid(c, c, indexing="ij")
    for i, im in enumerate(ims):
        cam = cams[im["cam"]]
        f, cx, cy, H = cam["K"][0, 0], cam["K"][0, 2], cam["K"][1, 2], cam["h"]
        with torch.no_grad():
            r = render(Cam(cam["w"], H, f, im["c2w"]), g, Pipe, BG, 0.0, require_depth=True)
            d = r["median_depth"].reshape(1, 1, H, -1)
            d = torch.where((d > 0.05) & (r["mask"].reshape(d.shape) > 0.5), d, torch.full_like(d, 1e4))
            s = (rho * (vv - cy) / H)[..., None]
            w = torch.tensor(om[i], device="cuda", dtype=torch.float32) * s
            Rs = torch.eye(3, device="cuda") + skew(w) + 0.5 * skew(w) @ skew(w)
            ray = torch.stack([(uu - cx) / f, (vv - cy) / f, torch.ones_like(uu)], -1)
            ray = (Rs @ ray[..., None])[..., 0]
            p = torch.tensor(vel[i], device="cuda", dtype=torch.float32) * s
            x, y = uu, vv
            for _ in range(3):
                q = torch.stack([(x + 0.5) / cam["w"] * 2 - 1, (y + 0.5) / H * 2 - 1], -1)[None]
                z = F.grid_sample(d, q, mode="nearest", padding_mode="border", align_corners=False)[0, 0]
                X = p + z[..., None] * ray
                x, y = f * X[..., 0] / X[..., 2] + cx, f * X[..., 1] / X[..., 2] + cy
            out[i] = torch.stack([x - uu, y - vv], -1).cpu().numpy()
    np.savez(a.out, names=np.array([im["name"] for im in ims]), offset=out, readout_ms=rho)
    m = np.linalg.norm(out.astype(np.float32), axis=-1)
    print(f"{len(ims)} images, readout {rho:.2f} ms, shift px: median {np.median(m):.2f}, p90 {np.percentile(m, 90):.2f}, p99 {np.percentile(m, 99):.2f}")


if __name__ == "__main__":
    main()
