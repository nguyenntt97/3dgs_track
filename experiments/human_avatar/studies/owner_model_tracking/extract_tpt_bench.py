"""Extract color, depth, camera motion and calibration from a TPT-Bench bag.

Usage: python extract_tpt_bench.py <bag> <output folder> [workers]
Writes color/<stamp ns>.jpg and panorama/<stamp ns>.jpg (original bytes), depth/<stamp ns>.png (16 bit, mm, 0 = none),
lidar/<stamp ns>.npy (N x 4: x, y, z in the lidar frame in m, time after the stamp in s) and meta.json. Finished files are skipped.
"""
import io
import json
import os
import struct
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

from bag_reader import Bag, camera_info, compressed_image, depth_image, imu, odometry, point_cloud, std_header, tf_message

Z = "/zed2/zed_node/"
COLOR, DEPTH, ODOM = Z + "rgb/image_rect_color/compressed", Z + "depth/depth_registered", Z + "odom"
PANO, LIDAR, IMU = "/camera/color/image_raw/compressed", "/ouster/points", Z + "imu/data"
INFO = {"color": Z + "rgb/camera_info", "depth": Z + "depth/camera_info", "panorama": "/camera/color/camera_info"}
TOPICS = [COLOR, DEPTH, ODOM, PANO, LIDAR, IMU, "/tf_static", *INFO.values()]
bag = out = None


def start(path, folder):
    global bag, out
    bag, out = Bag(path), folder
    cv2.setNumThreads(1)


def save(path, data):
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def stamp_ns(b):
    """The stamp without rounding, so that it equals the names used by the dataset's own labels."""
    s, ns = struct.unpack_from("<II", b, 4)
    return s * 10**9 + ns


def work(pos):
    r = dict(color=[], depth=[], odom=[], panorama=[], lidar=[], imu=[], static=[], info={})
    for topic, rec, b in bag.messages(pos, TOPICS):
        if topic in (COLOR, PANO):
            t, fmt, data = compressed_image(b)
            k = "color" if topic == COLOR else "panorama"
            r[k].append(ns := stamp_ns(b))
            if not os.path.exists(p := f"{out}/{k}/{ns}.jpg"):
                save(p, data)
        elif topic == LIDAR:
            r["lidar"].append([ns := stamp_ns(b), rec])
            if not os.path.exists(p := f"{out}/lidar/{ns}.npy"):
                buf = io.BytesIO()
                np.save(buf, point_cloud(b))
                save(p, buf.getvalue())
        elif topic == IMU:
            t, q, gyro, acc = imu(b)
            r["imu"].append([t, *q.tolist(), *gyro.tolist(), *acc.tolist()])
        elif topic == DEPTH:
            ns = stamp_ns(b)
            r["depth"].append(ns)
            if not os.path.exists(p := f"{out}/depth/{ns}.png"):
                d = np.nan_to_num(depth_image(b)[1], nan=0, posinf=0, neginf=0)
                mm = np.where((d > 0) & (d < 65), d * 1000, 0).round().astype(np.uint16)
                save(p, cv2.imencode(".png", mm, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes())
        elif topic == ODOM:
            t, parent, child, x, q = odometry(b)
            r["odom"].append([t, *x.tolist(), *q.tolist(), parent, child])
        elif topic == "/tf_static":
            r["static"] += [[p, c, x.tolist(), q.tolist()] for _, p, c, x, q in tf_message(b)]
        else:
            i = camera_info(b)
            key = next(k for k, v in INFO.items() if v == topic)
            r["info"][key] = dict(frame=i["frame"], h=i["h"], w=i["w"], dist=i["dist"].tolist(), K=i["K"].tolist())
    return r


if __name__ == "__main__":
    path, folder = sys.argv[1:3]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, os.cpu_count() // 2)
    for k in ("color", "depth", "panorama", "lidar"):
        os.makedirs(f"{folder}/{k}", exist_ok=True)
    chunks, t0 = Bag(path).chunks_with(TOPICS), time.time()
    meta = dict(color=[], depth=[], odom=[], panorama=[], lidar=[], imu=[], static=[], info={})
    with Pool(n, start, (path, folder)) as pool:
        for i, r in enumerate(pool.imap_unordered(work, chunks), 1):
            for k in ("color", "depth", "odom", "panorama", "lidar", "imu", "static"):
                meta[k] += r[k]
            meta["info"].update(r["info"])
            if i % 200 == 0 or i == len(chunks):
                print(f"{i}/{len(chunks)} chunks, {time.time() - t0:.0f} s", flush=True)
    for k in ("color", "depth", "odom", "panorama", "lidar", "imu"):
        meta[k].sort()
    save(f"{folder}/meta.json", json.dumps(meta).encode())
    print("done:", {k: len(meta[k]) for k in ("color", "depth", "odom", "panorama", "lidar", "imu")}, flush=True)
