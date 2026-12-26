#!/usr/bin/env python3
"""Turn an Eyeful Tower room into a head-height training set and held-out low and high photos.

  python prepare.py office_view2            writes data/robot_height_views/scenes/<room>/ and split_<room>.json here

Photos are centre-cropped by whole pixels (no resampling), so the principal point is the image centre, as RaDe-GS expects.
Roles: train (base training), high30 / low30 (added in the variants of the same name), low_train (poses only, for Difix3D),
test_low / test_high (held-out spots). Low photos at training spots that are not in low30 are never written to disk.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "third_party/RaDe-GS"))
from scene.dataset_readers import storePly  # noqa: E402

LOW, HIGH, MAX_SPOTS, W, H = range(10, 13), range(19, 28), 100, 704, 1088


def qvec(R):
    q = pycolmap.Rotation3d(R).quat  # x y z w
    return [q[3], q[0], q[1], q[2]]


def main(room):
    src = ROOT / "data/robot_height_views/eyeful" / room
    dst = ROOT / "data/robot_height_views/scenes" / room
    spot = {k["cameraId"].split("/")[1]: k["frameId"] for k in json.loads((src / "cameras.json").read_text())["KRT"]}
    rec = pycolmap.Reconstruction(str(src / "colmap/sparse/0"))
    byname = {im.name: im for im in rec.images.values()}
    rig = lambda n: int(n.split("_")[0])  # noqa: E731
    spots = sorted(set(spot.values()))
    test = spots[3::6]
    train = [s for s in spots if s not in test]
    if len(train) > MAX_SPOTS:
        train = [train[i] for i in np.linspace(0, len(train) - 1, MAX_SPOTS).round().astype(int)]
    test, train = set(test), set(train)
    rng = np.random.default_rng(0)
    pick = lambda c, n: set(rng.choice(sorted(c), n, replace=False).tolist())  # noqa: E731
    sp = {n: spot[n.rsplit(".", 1)[0]] for n in byname}
    hi = [n for n in byname if rig(n) in HIGH and sp[n] in train]
    lo = [n for n in byname if rig(n) in LOW and sp[n] in train]
    high30, low30 = pick(hi, 30), pick(lo, 30)
    role = {n: "high30" if n in high30 else "train" for n in hi}
    role |= {n: "low30" if n in low30 else "low_train" for n in lo}
    role |= {n: "test_low" if rig(n) in LOW else "test_high" for n in byname if sp[n] in test and (rig(n) in LOW or rig(n) in HIGH)}

    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "base/sparse/0").mkdir(parents=True, exist_ok=True)
    views, camtxt, imtxt = {}, [], []
    for i, (n, r) in enumerate(sorted(role.items()), 1):
        im = byname[n]
        cam = rec.cameras[im.camera_id]
        photo = Image.open(src / "colmap/images_8" / n)
        w0, h0 = photo.size
        w, h = W - (w0 - W) % 2, H - (h0 - H) % 2
        assert w0 >= w and h0 >= h and abs(cam.params[2] / cam.width - 0.5) < 1e-3 and abs(cam.params[3] / cam.height - 0.5) < 1e-3
        l, t = (w0 - w) // 2, (h0 - h) // 2
        if r != "low_train":
            photo.convert("RGB").crop((l, t, l + w, t + h)).save(dst / "images" / n.replace(".jpg", ".png"), compress_level=1)
        fx, fy = cam.params[0] * w0 / cam.width, cam.params[1] * h0 / cam.height
        m = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        w2c = np.eye(4)
        w2c[:3] = m.matrix()
        views[n[:-4]] = dict(role=r, spot=int(sp[n]), rig=rig(n), w=w, h=h, fx=float(fx), fy=float(fy), c2w=np.linalg.inv(w2c).tolist())
        if r == "train":
            camtxt.append(f"{i} PINHOLE {w} {h} {fx} {fy} {w / 2} {h / 2}")
            imtxt.append(" ".join(map(str, [i, *qvec(w2c[:3, :3]), *w2c[:3, 3], i, n.replace(".jpg", ".png")])) + "\n")
    (dst / "views.json").write_text(json.dumps(views))
    s = dst / "base/sparse/0"
    (s / "cameras.txt").write_text("\n".join(camtxt) + "\n")
    (s / "images.txt").write_text("\n".join(imtxt) + "\n")
    if not (dst / "base/images").exists():
        (dst / "base/images").symlink_to("../images")

    tr = {byname[n].image_id for n, r in role.items() if r == "train"}
    keep = [p for p in rec.points3D.values() if len({e.image_id for e in p.track.elements} & tr) >= 2]
    storePly(str(s / "points3D.ply"), np.array([p.xyz for p in keep]), np.array([p.color for p in keep]))
    names = {r: sorted(k for k, v in views.items() if v["role"] == r) for r in ("high30", "low30", "test_low", "test_high")}
    out = Path(__file__).parent / f"split_{room}.json"
    out.write_text(json.dumps(dict(train_spots=sorted(train), test_spots=sorted(test), **names), indent=1))

    # check: the coloured points must match the colours of the photo they project into
    from collections import Counter
    good, base = [], []
    xyz, col = np.array([p.xyz for p in keep]), np.array([p.color for p in keep], float)
    ids = [n for n, r in role.items() if r == "test_low"][:12]
    for n in ids:
        v = views[n[:-4]]
        im = byname[n]
        sel = [i for i, p in enumerate(keep) if any(e.image_id == im.image_id for e in p.track.elements)]
        if len(sel) < 20:
            continue
        w2c = np.linalg.inv(np.array(v["c2w"]))
        x = xyz[sel] @ w2c[:3, :3].T + w2c[:3, 3]
        uv = np.c_[v["fx"] * x[:, 0] / x[:, 2] + v["w"] / 2, v["fy"] * x[:, 1] / x[:, 2] + v["h"] / 2]
        ph = np.asarray(Image.open(dst / "images" / (n[:-4] + ".png")), float)
        ok = (uv > 0).all(1) & (uv[:, 0] < v["w"]) & (uv[:, 1] < v["h"])
        a = ph[uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
        good.append(np.abs(a - col[sel][ok]).mean())
        base.append(np.abs(a - rng.permutation(col[sel][ok])).mean())
    print(room, dict(Counter(role.values())), "points", len(keep), "of", len(rec.points3D))
    print(f"projection check: colour error {np.mean(good):.1f} against {np.mean(base):.1f} for shuffled points (0 to 255)")


if __name__ == "__main__":
    main(sys.argv[1])
