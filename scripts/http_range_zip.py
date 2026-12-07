"""Read selected archive members over bounded HTTP ranges; never fetch whole datasets."""
import io
import time

import httpx


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url, max_read=64 * 1024 * 1024):
        self.url, self.position, self.max_read = url, 0, max_read
        self.client = httpx.Client(timeout=45, follow_redirects=True, headers={"Accept-Encoding": "identity"})
        response = self.client.head(url)
        response.raise_for_status()
        self.size = int(response.headers["content-length"])
        self.cache_start, self.cache = 0, b""
        self.downloaded = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        value = offset if whence == io.SEEK_SET else self.position + offset if whence == io.SEEK_CUR else self.size + offset
        if value < 0: raise ValueError("Negative archive position")
        self.position = value
        return value

    def read(self, size=-1):
        if size < 0: size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0: return b""
        if size > self.max_read: raise ValueError(f"Refusing unbounded archive read: {size}")
        offset = self.position - self.cache_start
        if 0 <= offset and offset + size <= len(self.cache):
            value = self.cache[offset:offset + size]
        else:
            end = min(self.size - 1, self.position + max(size, 65536) - 1)
            for attempt in range(4):
                try:
                    response = self.client.get(self.url, headers={"Range": f"bytes={self.position}-{end}"})
                    response.raise_for_status()
                    break
                except httpx.HTTPError:
                    if attempt == 3: raise
                    time.sleep(attempt + 1)
            if response.status_code != 206: raise RuntimeError("Source does not honor HTTP Range; full download refused")
            self.cache_start, self.cache = self.position, response.content
            if len(self.cache) != end - self.position + 1: raise IOError("Truncated HTTP range")
            self.downloaded += len(self.cache)
            value = self.cache[:size]
        self.position += len(value)
        return value

    def close(self):
        self.client.close()
        super().close()
