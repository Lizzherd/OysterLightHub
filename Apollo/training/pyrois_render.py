"""Acquire a bounded subset of Microsoft's public FaceSynthetics ZIP for local research.

The subset uses the standard HTTP Range support of the official data server.
Verify its pinned central directory and per-file CRCs before creating the local ZIP.
Only images and semantic annotations are kept in the paired sample archive.
"""

import argparse
import hashlib
import re
import struct
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile, ZipInfo

SOURCE = "https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2021/dataset_100000.zip"
SIZE = 34155446852
INDEX = 34134273134
TRUST = "8aa624d97756d18d400ba00f664eafd85b61661ca91360a7fdd4a7cbb7f59c2c"
START = 57400
STOP = 61496
CHUNK = 256


def block(path, begin, end):
    for i in range(5):
        have = path.stat().st_size if path.is_file() else 0
        if have == end - begin:
            return
        if have > end - begin:
            raise ValueError("Range size mismatch")
        position = begin + have
        req = urllib.request.Request(
            SOURCE,
            headers={
                "User-Agent": "OysterLightLab/Pyrois noncommercial research",
                "Range": f"bytes={position}-{end - 1}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=85) as r:
                if (
                    r.status != 206
                    or r.headers.get("Content-Range") != f"bytes {position}-{end - 1}/{SIZE}"
                ):
                    raise ValueError("MS archive changed or range unavailable")
                with path.open("ab") as f:
                    while b := r.read(1024**2):
                        if f.tell() + len(b) > end - begin:
                            raise ValueError("Wrong response size")
                        f.write(b)
                if path.stat().st_size == end - begin:
                    return
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise
        except (TimeoutError, ConnectionError, urllib.error.URLError) as err:
            print("Retry", path.name, type(err).__name__, flush=True)
        time.sleep(2**i)
    raise ValueError("Incomplete download")


def ranges(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRUST:
        raise ValueError("Different central directory")
    offset = 0
    result = {}
    for i in range((STOP + 1) * 3):
        r = struct.unpack_from("<4s6H3I5H2I", raw, offset)
        if r[0] != b"PK\x01\x02" or r[4] != 0 or r[3] != 0 or r[8] != r[9]:
            raise ValueError("Expected stored members")
        a = offset + 46
        b = a + r[10]
        offset = b + r[11] + r[12]
        if i < START * 3:
            continue
        name = raw[a:b].decode("ascii")
        if not re.fullmatch(r"\d{6}(?:\.png|_seg\.png|_ldmks\.txt)", name):
            raise ValueError("Unknown source member")
        if r[11] != 12 or struct.unpack_from("<HH", raw, b) != (1, 8):
            raise ValueError("Wrong ZIP64 member")
        loc = struct.unpack_from("<Q", raw, b + 4)[0]
        result[name] = (loc, r[9], r[7])
    return result


def checked(stream, base, members, name):
    off, size, crc = members[name]
    stream.seek(off - base)
    r = struct.unpack("<4s5H3I2H", stream.read(30))
    if r[0] != b"PK\x03\x04" or r[3] != 0 or stream.read(r[-2]).decode("ascii") != name:
        raise ValueError("Missing file")
    stream.read(r[-1])
    body = stream.read(size)
    if len(body) != size or zlib.crc32(body) != crc:
        raise ValueError("Corrupt file")
    return body


def collect(root):
    root.mkdir(exist_ok=True, parents=True)
    index = root / "ms-dir.bin"
    block(index, INDEX, SIZE)
    members = ranges(index)
    chunks = []
    for i in range(START, STOP, CHUNK):
        a = members[f"{i:06}.png"][0]
        b = members[f"{i + CHUNK:06}.png"][0]
        chunks.append((root / f"render-{i}.part", a, b, i))
    t = time.monotonic()

    def obtain(args):
        path, a, b, i = args
        block(path, a, b)
        print(i, b - a, round(time.monotonic() - t, 2), flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(obtain, chunks))
    temp = root / "render.pending"
    with ZipFile(temp, "w", allowZip64=True) as z:
        for path, a, b, i in chunks:
            with path.open("rb") as f:
                for j in range(i, i + CHUNK):
                    for suffix in [".png", "_seg.png"]:
                        name = f"{j:06}" + suffix
                        entry = ZipInfo(name)
                        entry.create_system = 0
                        z.writestr(entry, checked(f, a, members, name))
    with temp.open("rb") as f:
        print("Subset SHA-256", hashlib.file_digest(f, "sha256").hexdigest(), flush=True)
    temp.replace(root / "render.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    collect(parser.parse_args().directory)
