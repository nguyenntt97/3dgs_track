#!/usr/bin/env python3
"""Score folders of rendered test views against the held-out photos.  python score.py ROOM NAME=DIR [NAME=DIR ...]

Writes outputs/robot_height_views/scores/<room>_<name>.csv, one row per photo. Every folder goes through the same steps:
8-bit image, one gain and offset per colour channel fitted to the photo, then PSNR, SSIM and LPIPS (VGG).
"""

import csv
import math
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image

from common import DATA, OUT, nvs, photo, views

LAB = {2: "seen", 1: "steep", 0: "never"}
lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).cuda().eval()
room = sys.argv[1]
labels = np.load(DATA / "scenes" / room / "labels.npz")
T = lambda x: torch.tensor(np.array(x), device="cuda").permute(2, 0, 1).float() / 255  # noqa: E731
(OUT / "scores").mkdir(parents=True, exist_ok=True)
for a in sys.argv[2:]:
    name, d = a.split("=", 1)
    rows = []
    for n, v in views(room, "test_low", "test_high").items():
        gt = T(photo(room, n))
        with torch.no_grad():
            x = nvs.color_fit(T(Image.open(Path(d) / "test" / f"{n}.png")), gt).clamp(0, 1)
            se, lm = ((x - gt) ** 2).mean(0), lp(x[None] * 2 - 1, gt[None] * 2 - 1)[0, 0]
        row = dict(image=n, set=v["role"], spot=v["spot"], psnr=-10 * math.log10(se.mean().item()), ssim=nvs.ssim(x, gt), lpips=lm.mean().item())
        lab = np.kron(labels[n], np.ones((4, 4), np.uint8))[: v["h"], : v["w"]]
        for k, s in LAB.items():
            m = torch.tensor(lab == k, device="cuda")
            row[f"n_{s}"] = int(m.sum())
            row[f"mse_{s}"] = se[m].mean().item() if m.any() else ""
            row[f"lpips_{s}"] = lm[m].mean().item() if m.any() else ""
        rows.append(row)
    with open(OUT / "scores" / f"{room}_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    for s in ("test_low", "test_high"):
        sel = [r for r in rows if r["set"] == s]
        line = {k: round(float(np.mean([r[k] for r in sel])), 4) for k in ("psnr", "ssim", "lpips")}
        for q in LAB.values():
            c = np.array([[r[f"n_{q}"], r[f"mse_{q}"], r[f"lpips_{q}"]] for r in sel if r[f"n_{q}"]], float)
            if len(c):
                mse, l = (c[:, 0:1] * c[:, 1:]).sum(0) / c[:, 0].sum()
                line[q] = f"{-10 * math.log10(mse):.2f} dB / {l:.3f}"
        print(name, s, len(sel), line, flush=True)
