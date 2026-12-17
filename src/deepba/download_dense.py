"""Fetch up to 40 evenly spaced frames of every TEST sequence -> images + dense_test.json, to study the frame sampling protocol."""
import gzip
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from categories import CATEGORIES
from download_co3d import camera, valid
from httpzip import HttpFile
from match import manifest

root = Path(__file__).resolve().parents[2] / "data/co3dv2"
links = json.load(open(root / "meta/links_full.json"))


def job(cat):
    want = {r["sequence"] for r in manifest(root) if r["split"] == "test" and r["category"] == cat}; fr = {s: [] for s in want}; out = []
    for fa in json.loads(gzip.open(root / "meta" / cat / "frame_annotations.jgz").read()):
        if fa["sequence_name"] in want and valid(fa):
            fr[fa["sequence_name"]].append(fa)
    for url in [u for u in links[cat] if not u.endswith("_000.zip")]:
        if not want:
            break
        z = zipfile.ZipFile(HttpFile(url, block=1 << 18)); names = {i.filename: i for i in z.infolist() if "/images/" in i.filename}
        for s in sorted(want & {n.split("/")[1] for n in names}):
            fs = sorted((x for x in fr[s] if x["image"]["path"] in names), key=lambda x: x["frame_number"])
            rec = dict(category=cat, sequence=s, split="test", n_total=len(fs), frames=[])
            for k in np.unique(np.linspace(0, len(fs) - 1, 40).round().astype(int)):
                p = fs[k]["image"]["path"]; dst = root / "images" / p; dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    dst.write_bytes(z.read(names[p]))
                rec["frames"].append(dict(path=f"images/{p}", **camera(fs[k])))
            out.append(rec); want.discard(s)
    print(cat, len(out), flush=True)
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(14) as ex:
        r = sum(ex.map(job, CATEGORIES), [])
    json.dump(r, open(root / "dense_test.json", "w")); print(len(r), "sequences", sum(len(x["frames"]) for x in r), "frames")
