"""Minimal ROS1 bag reader (plain or bz2 chunks), so that no ROS install is needed. Read-only."""
import bz2
import struct

import numpy as np


def _header(b):
    o, d = 0, {}
    while o < len(b):
        n = struct.unpack_from("<I", b, o)[0]
        k, v = b[o + 4:o + 4 + n].split(b"=", 1)
        d[k.decode()] = v
        o += 4 + n
    return d


class Bag:
    def __init__(self, path):
        self.f = open(path, "rb")
        assert self.f.readline().startswith(b"#ROSBAG V2.0")
        head, n = self._record()
        self.f.seek(struct.unpack("<Q", head["index_pos"])[0])
        self.topics, chunks = {}, []
        while (r := self._record()):
            h, n = r
            data = self.f.read(n)
            if h["op"][0] == 7:
                self.topics.setdefault(h["topic"].decode(), []).append(struct.unpack("<I", h["conn"])[0])
            elif h["op"][0] == 6:
                conns = {struct.unpack_from("<I", data, i)[0] for i in range(0, n, 8)}
                chunks.append((struct.unpack("<Q", h["chunk_pos"])[0], conns))
        self.chunks = chunks

    def _record(self):
        b = self.f.read(4)
        if len(b) < 4:
            return None
        h = _header(self.f.read(struct.unpack("<I", b)[0]))
        return h, struct.unpack("<I", self.f.read(4))[0]

    def chunks_with(self, topics):
        want = {c for t in topics for c in self.topics[t]}
        return [pos for pos, conns in self.chunks if conns & want]

    def messages(self, pos, topics):
        """[(topic, record time in s, message bytes)] of one chunk."""
        name = {c: t for t in topics for c in self.topics[t]}
        self.f.seek(pos)
        h, n = self._record()
        data = self.f.read(n)
        if h["compression"] == b"bz2":
            data = bz2.decompress(data)
        else:
            assert h["compression"] == b"none", h["compression"]
        o, out = 0, []
        while o < len(data):
            k = struct.unpack_from("<I", data, o)[0]
            head = _header(data[o + 4:o + 4 + k])
            o += 4 + k
            m = struct.unpack_from("<I", data, o)[0]
            if head["op"][0] == 2 and (t := name.get(struct.unpack("<I", head["conn"])[0])):
                s, ns = struct.unpack("<II", head["time"])
                out.append((t, s + ns * 1e-9, data[o + 4:o + 4 + m]))
            o += 4 + m
        return out


def std_header(b):
    """Returns (stamp in s, frame id, offset after the header)."""
    _, s, ns, n = struct.unpack_from("<IIII", b, 0)
    return s + ns * 1e-9, b[16:16 + n].decode(), 16 + n


def _string(b, o):
    n = struct.unpack_from("<I", b, o)[0]
    return b[o + 4:o + 4 + n].decode(), o + 4 + n


def compressed_image(b):
    t, _, o = std_header(b)
    fmt, o = _string(b, o)
    n = struct.unpack_from("<I", b, o)[0]
    return t, fmt, b[o + 4:o + 4 + n]


def depth_image(b):
    """Depth in meters. NaN or inf where there is none."""
    t, _, o = std_header(b)
    h, w = struct.unpack_from("<II", b, o)
    enc, o = _string(b, o + 8)
    o += 1 + 4
    n = struct.unpack_from("<I", b, o)[0]
    raw = b[o + 4:o + 4 + n]
    if enc == "32FC1":
        return t, np.frombuffer(raw, "<f4").reshape(h, w)
    assert enc in ("16UC1", "mono16"), enc
    d = np.frombuffer(raw, "<u2").reshape(h, w).astype(np.float32) / 1000
    return t, np.where(d > 0, d, np.nan)


def camera_info(b):
    t, frame, o = std_header(b)
    h, w = struct.unpack_from("<II", b, o)
    _, o = _string(b, o + 8)
    n = struct.unpack_from("<I", b, o)[0]
    dist = np.frombuffer(b, "<f8", n, o + 4)
    K = np.frombuffer(b, "<f8", 9, o + 4 + 8 * n).reshape(3, 3)
    return dict(t=t, frame=frame, h=h, w=w, dist=dist, K=K)


def odometry(b):
    """(stamp, parent frame, child frame, position, quaternion xyzw)"""
    t, parent, o = std_header(b)
    child, o = _string(b, o)
    v = np.frombuffer(b, "<f8", 7, o)
    return t, parent, child, v[:3], v[3:]


def tf_message(b):
    n, o, out = struct.unpack_from("<I", b, 0)[0], 4, []
    for _ in range(n):
        t, parent, k = std_header(b[o:])
        child, o = _string(b, o + k)
        v = np.frombuffer(b, "<f8", 7, o)
        o += 56
        out.append((t, parent, child, v[:3], v[3:]))
    return out


def imu(b):
    """(stamp, orientation xyzw, angular velocity in rad/s, acceleration in m/s2)"""
    t, _, o = std_header(b)
    v = np.frombuffer(b, "<f8", 37, o)
    return t, v[:4], v[13:16], v[25:28]


def point_cloud(b):
    """N x 4 float32: x, y, z in m and the time after the stamp in s. Reads the Ouster layout; empty returns are left out."""
    _, _, o = std_header(b)
    n, o, off = struct.unpack_from("<I", b, o + 8)[0], o + 12, {}
    for _ in range(n):
        name, o = _string(b, o)
        off[name] = struct.unpack_from("<I", b, o)[0]
        o += 9
    _, step, _, size = struct.unpack_from("<BIII", b, o)
    raw = np.frombuffer(b, np.uint8, size, o + 13).reshape(-1, step)
    col = lambda name, kind: raw[:, off[name]:off[name] + 4].copy().view(kind)[:, 0]
    p = np.stack([col("x", "<f4"), col("y", "<f4"), col("z", "<f4"), col("t", "<u4").astype(np.float32) * 1e-9], 1)
    return p[np.abs(p[:, :3]).sum(1) > 0.1]
