"""Read the GoPro metadata track (GPMF): gyroscope, accelerometer, exposure time, sensor gain.

Sample times are video media times (s): each payload's samples are spread evenly over that payload's duration.
"""

from __future__ import annotations

import csv
import io
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

TYPES = {"b": "b", "B": "B", "s": "h", "S": "H", "l": "i", "L": "I", "f": "f", "d": "d", "j": "q", "J": "Q"}


def _klv(buf):
    p = 0
    while p + 8 <= len(buf):
        key, typ, size, rep = buf[p:p + 4], buf[p + 4], buf[p + 5], struct.unpack(">H", buf[p + 6:p + 8])[0]
        if key == b"\0\0\0\0":
            return
        n = size * rep
        yield key.decode("latin1"), chr(typ) if typ else "", rep, buf[p + 8:p + 8 + n]
        p += 8 + (n + 3) // 4 * 4


def _values(typ, rep, data):
    c = TYPES[typ]
    a = np.array(struct.unpack(f">{len(data) // struct.calcsize(c)}{c}", data), np.float64)
    return a.reshape(rep, -1) if rep else a.reshape(0, 1)


def _run(cmd):
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


def read_gpmf(video: Path, keys=("GYRO", "ACCL", "SHUT", "ISOG")) -> dict:
    """{key: (t_s (N,), values (N,C))}; keys missing from the file are absent from the result."""
    streams = json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]))["streams"]
    idx = [s["index"] for s in streams if s.get("codec_tag_string") == "gpmd"]
    if not idx:
        return {}
    pk = _run(["ffprobe", "-v", "error", "-select_streams", str(idx[0]), "-show_entries",
               "packet=pts_time,duration_time,size", "-of", "csv=p=0", str(video)]).decode()
    packets = [(float(r[0]), float(r[1]), int(r[2])) for r in csv.reader(io.StringIO(pk)) if r]
    raw = _run(["ffmpeg", "-v", "error", "-i", str(video), "-map", f"0:{idx[0]}", "-c", "copy", "-f", "data", "-"])
    assert len(raw) == sum(p[2] for p in packets), "GPMF payload sizes do not add up"
    out = {k: ([], []) for k in keys}
    p = 0
    for t0, dur, n in packets:
        for key, _, _, dev in _klv(raw[p:p + n]):
            if key != "DEVC":
                continue
            for k2, _, _, strm in _klv(dev):
                if k2 != "STRM":
                    continue
                scale = 1.0
                for k3, typ, rep, data in _klv(strm):
                    if k3 == "SCAL":
                        scale = _values(typ, rep, data).ravel()
                    elif k3 in out and rep:
                        out[k3][0].append(t0 + np.arange(rep) / rep * dur)
                        out[k3][1].append(_values(typ, rep, data) / scale)
        p += n
    return {k: (np.concatenate(t), np.concatenate(v)) for k, (t, v) in out.items() if t}
