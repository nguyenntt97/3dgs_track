"""Add frames to the CO3Dv2 training sequences already in manifest.json (HTTP range reads into the official zips).

Each sequence gets --frames frames spread over the video (one per equal-length bin). The frames already on disk are
kept: a bin holding one of them reuses it, so the old 16-frame set is a subset of the new one.
Same sequences, same frame filter and camera conversion as download_co3d.py; test sequences are not touched.
Writes images/<cat>/<seq>/frameXXXXXX.jpg, parts_<frames>/<cat>.json and manifest_<frames>.json (manifest.json unchanged).
Re-running skips finished categories.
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
from tqdm import tqdm

from categories import CATEGORIES
from download_co3d import camera, valid
from httpzip import HttpFile


def process(cat, old, root, links, a, bar):
    done = root / f"parts_{a.frames}" / f"{cat}.json"
    if done.exists():
        bar.update(len(old)); return json.load(open(done))
    rng = random.Random(f"{a.seed}-more-{cat}")
    frames = defaultdict(list)
    for fa in json.loads(gzip.open(root / "meta" / cat / "frame_annotations.jgz").read()):
        if valid(fa):
            frames[fa["sequence_name"]].append(fa)
    todo = {r["sequence"]: r for r in old}; out, fetched, short = [], 0, 0
    for url in [u for u in links[cat] if not u.endswith("_000.zip")]:
        if not todo:
            break
        f = HttpFile(url, block=1 << 18); z = zipfile.ZipFile(f)
        infos = {i.filename: i for i in z.infolist() if "/images/" in i.filename}
        for seq in sorted({n.split("/")[1] for n in infos} & set(todo)):
            rec = todo.pop(seq)
            fs = sorted((x for x in frames[seq] if x["image"]["path"] in infos), key=lambda x: x["frame_number"])
            have = {Path(fr["path"]).name for fr in rec["frames"]}
            idx_have = [i for i, x in enumerate(fs) if Path(x["image"]["path"]).name in have]
            assert len(idx_have) == len(have), f"{cat}/{seq}: frames on disk are missing from the annotations"
            n = min(a.frames, len(fs)); short += n < a.frames
            e = np.linspace(0, len(fs), n + 1).astype(int); pick = []
            for b in range(n):
                mine = [i for i in idx_have if e[b] <= i < e[b + 1]]
                pick.append(mine[0] if mine else rng.randrange(e[b], e[b + 1]))
            pick = sorted(set(pick) | set(idx_have))
            new = dict(rec, frames=[])
            for i in pick:
                p = fs[i]["image"]["path"]; dst = root / "images" / cat / seq / Path(p).name
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_suffix(".part")
                    tmp.write_bytes(z.read(infos[p])); tmp.rename(dst)
                new["frames"].append(dict(path=str(dst.relative_to(root)), **camera(fs[i])))
            out.append(new); bar.update(1)
        fetched += f.downloaded
    done.parent.mkdir(exist_ok=True); json.dump(out, open(done, "w"))
    tqdm.write(f"{cat}: {len(out)}/{len(old)} sequences, {sum(len(r['frames']) for r in out)} frames"
               f"{f', {short} with fewer than {a.frames} usable frames' if short else ''}"
               f"{f', NOT FOUND: {sorted(todo)}' if todo else ''}, {fetched / 1e6:.0f} MB fetched")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2] / "data/co3dv2")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    links = json.load(open(a.root / "meta/links_full.json"))
    train = defaultdict(list)
    for r in json.load(open(a.root / "manifest.json")):
        if r["split"] == "train":
            train[r["category"]].append(r)
    with tqdm(total=sum(map(len, train.values())), unit="seq", desc=f"CO3D train, {a.frames} frames", dynamic_ncols=True) as bar, \
            ThreadPoolExecutor(a.workers) as ex:
        recs = sum(ex.map(lambda c: process(c, train[c], a.root, links, a, bar), CATEGORIES), [])
    json.dump(recs, open(a.root / f"manifest_{a.frames}.json", "w"))
    print(f"manifest_{a.frames}.json: {len(recs)} train sequences, {sum(len(r['frames']) for r in recs)} frames")
