#!/usr/bin/env python3
"""Copy the small result files from outputs/ (not in git) to results/ (in git).  python export_results.py

Tables, logs and per-photo scores only. Models, renders, pictures and datasets stay in data/ and outputs/.
"""

import csv
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
O, R = HERE.parents[3] / "outputs/robot_height_views", HERE / "results"
R.mkdir(exist_ok=True)
for f in ("all_rooms.txt", "pilot_office_view2.txt", "diagnosis.txt"):   # summary.md is edited in results/ directly
    shutil.copyfile(O / f, R / f)
shutil.copyfile(O / "run_full.log", R / "run_log.txt")  # *.log is ignored by git
(R / "labels.txt").write_text("".join(f.read_text() for f in sorted(O.glob("labels_*.txt"))))
rows = {}
for f in sorted((O / "scores").glob("*.csv")):
    room, variant, seed = re.fullmatch(r"(.+)_([a-z0-9]+)_s(\d)", f.stem).groups()
    for r in csv.DictReader(open(f)):
        r = {k: f"{float(x):.5g}" if k[:3] in ("psn", "ssi", "lpi", "mse") and x else x for k, x in r.items()}
        rows.setdefault(room, []).append(dict(variant=variant, seed=seed, **r))
for room, x in rows.items():
    with open(R / f"scores_{room}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, x[0], lineterminator="\n")
        w.writeheader()
        w.writerows(x)
