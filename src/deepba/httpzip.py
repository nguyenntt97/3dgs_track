"""Read members of a remote zip with HTTP range requests (stdlib only)."""
import io
import time
import urllib.request


def fetch_range(url, start, end, tries=5):
    """Bytes [start, end] inclusive."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise RuntimeError(f"server ignored the range request (HTTP {r.status})")
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError("short read")
            return data
        except RuntimeError:
            raise
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP ranges; reads ahead by `block` bytes."""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos = url, block, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.buf, self.buf_start = b"", 0
        self.downloaded = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        a = self.pos - self.buf_start
        if a < 0 or a + n > len(self.buf):
            end = min(self.pos + max(n, self.block), self.size) - 1
            self.buf, self.buf_start, a = fetch_range(self.url, self.pos, end), self.pos, 0
            self.downloaded += len(self.buf)
        self.pos += n
        return self.buf[a:a + n]
