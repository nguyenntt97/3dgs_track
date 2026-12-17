"""Fetch only the CO3Dv2 frames needed for the DeepBA check (HTTP range reads into the official zips).

Test : held-out sequences = fewview_dev "test" split, viewpoint quality > --min-quality, up to 5 per category, 10 random frames.
Train: fewview_dev "train" split, --train-seqs spread over the 41 categories, 16 frames spread over the sequence.
Writes images/<cat>/<seq>/frameXXXXXX.jpg and manifest.json (OpenCV world->camera, focal in pixels).
"""
import argparse
import gzip
import json
import random
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from categories import CATEGORIES
from httpzip import HttpFile


def camera(fa):
    H, W = fa["image"]["size"]
    vp = fa["viewpoint"]
    assert vp["intrinsics_format"] == "ndc_isotropic"
    flip = np.diag([-1.0, -1.0, 1.0])                      # PyTorch3D (x left, y up, row vectors) -> OpenCV
    s = min(H, W) / 2
    return dict(R=(flip @ np.array(vp["R"]).T).tolist(), t=(flip @ np.array(vp["T"])).tolist(),
                f=[vp["focal_length"][0] * s, vp["focal_length"][1] * s],
                c=[W / 2 - vp["principal_point"][0] * s, H / 2 - vp["principal_point"][1] * s], size=[H, W])


def valid(fa):
    T, f = np.array(fa["viewpoint"]["T"]), np.array(fa["viewpoint"]["focal_length"])
    return np.isfinite(T).all() and np.abs(T).max() < 1e3 and (f > 0.1).all() and (f < 50).all()


def process(cat, root, links, a):
    done = root / "parts" / f"{cat}.json"
    if done.exists():
        return json.load(open(done))
    rng = random.Random(f"{a.seed}-{cat}")
    m = root / "meta" / cat
    sets = json.load(open(m / "set_lists_fewview_dev.json"))
    quality = {s["sequence_name"]: s["viewpoint_quality_score"] or -1
               for s in json.loads(gzip.open(m / "sequence_annotations.jgz").read())}
    frames = defaultdict(list)
    for fa in json.loads(gzip.open(m / "frame_annotations.jgz").read()):
        if valid(fa):
            frames[fa["sequence_name"]].append(fa)
    ok = lambda s: quality.get(s, -1) > a.min_quality and len(frames[s]) >= 50
    test_all = {x[0] for x in sets["test"]}
    pools = {"test": sorted(filter(ok, test_all)),
             "train": sorted(s for s in {x[0] for x in sets["train"]} - test_all if ok(s))}
    for p in pools.values():
        rng.shuffle(p)
    quota = {"test": a.test_per_cat, "train": -(-a.train_seqs // len(CATEGORIES))}
    # Test sequences are fixed in advance; train sequences are taken from whichever archives get opened.
    want_test, want_train = set(pools["test"][:quota["test"]]), set(pools["train"])
    out, n_train, bytes_ = [], 0, 0
    for url in [u for u in links[cat] if not u.endswith("_000.zip")]:
        if not want_test and n_train >= quota["train"]:
            break
        f = HttpFile(url, block=1 << 18)
        z = zipfile.ZipFile(f)
        infos = {i.filename: i for i in z.infolist() if "/images/" in i.filename}
        here = sorted({n.split("/")[1] for n in infos})
        rng.shuffle(here)
        for seq in here:
            split = "test" if seq in want_test else "train" if seq in want_train and n_train < quota["train"] else None
            if split is None:
                continue
            fs = sorted((x for x in frames[seq] if x["image"]["path"] in infos), key=lambda x: x["frame_number"])
            n = 10 if split == "test" else a.train_frames
            if len(fs) < n:
                continue
            if split == "test":
                pick = sorted(rng.sample(range(len(fs)), n))
            else:
                e = np.linspace(0, len(fs), n + 1).astype(int)
                pick = [rng.randrange(e[i], e[i + 1]) for i in range(n)]
            rec = dict(category=cat, sequence=seq, split=split, frames=[])
            for i in pick:
                p = fs[i]["image"]["path"]
                dst = root / "images" / cat / seq / Path(p).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(infos[p]))
                rec["frames"].append(dict(path=str(dst.relative_to(root)), **camera(fs[i])))
            out.append(rec)
            if split == "test":
                want_test.discard(seq)
            else:
                n_train += 1
        bytes_ += f.downloaded
    done.parent.mkdir(exist_ok=True)
    json.dump(out, open(done, "w"))
    print(f"{cat}: test {sum(r['split'] == 'test' for r in out)} (missing {len(want_test)}), train {n_train}, "
          f"{bytes_ / 1e6:.0f} MB fetched", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "data/co3dv2")
    ap.add_argument("--train-seqs", type=int, default=1500)
    ap.add_argument("--train-frames", type=int, default=16)
    ap.add_argument("--test-per-cat", type=int, default=5)
    ap.add_argument("--min-quality", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    links = json.load(open(a.root / "meta/links_full.json"))
    with ThreadPoolExecutor(a.workers) as ex:
        recs = sum(ex.map(lambda c: process(c, a.root, links, a), CATEGORIES), [])
    json.dump(recs, open(a.root / "manifest.json", "w"))
    for s in ("test", "train"):
        r = [x for x in recs if x["split"] == s]
        print(s, len(r), "sequences", sum(len(x["frames"]) for x in r), "frames", len({x["category"] for x in r}), "categories")
