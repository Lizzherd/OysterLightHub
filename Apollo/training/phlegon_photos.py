"""Fetch only approved Release 0 photo paths from the source index, checkpoint locally."""

import argparse
import collections
import concurrent.futures
import http.client
import io
import json
import re
import ssl
import threading
import time
import urllib.parse
from pathlib import Path

from PIL import Image

local = threading.local()
base = "labelmaterial.s3.amazonaws.com"


def dl(row):
    if type(row["id"]) != int or row["id"] < 1:
        raise ValueError("Unexpected photo ID")
    if not re.fullmatch(
        r"photos/[^/\\?#\x00-\x1f]+\.(?:jpg|JPG|jpeg)", row["original"]
    ):
        raise ValueError("Photo path")
    if not re.match(
        r"^https?://creativecommons\.org/licenses/by(?:-sa)?/", row["license"]
    ):
        return ("licence", 0)
    dest = p / "photos" / (str(row["id"]) + ".jpg")
    if dest.exists():
        with Image.open(dest) as im:
            if im.format != "JPEG" or im.width * im.height > 50_000_000:
                return ("skip", 0)
            im.verify()
        return ("cached", dest.stat().st_size)
    src = urllib.parse.quote("/" + row["original"])
    if not src.startswith("/photos/") or ".." in src:
        raise ValueError("Path")
    lastError = ""
    for trial in range(3):
        conn = getattr(local, "connection", None)
        if not conn:
            conn = local.connection = http.client.HTTPSConnection(
                base, timeout=48, context=ssl.create_default_context()
            )
        try:
            conn.request(
                "GET",
                src,
                headers={"User-Agent": "OysterLightLab-lighting-research/1.0"},
            )
            r = conn.getresponse()
            if r.status != 200:
                conn.close()
                local.connection = None
                if r.status in (400, 404, 403):
                    return ("http" + str(r.status), 0)
                raise ValueError(r.status)
            n = int(r.getheader("Content-Length", "0"))
            raw = r.read((24 << 20) + 1)
            if len(raw) > 24 << 20 or n != len(raw) or len(raw) < 1000:
                raise ValueError("size")
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            if im.width * im.height > 50000000 or im.format != "JPEG":
                return ("skip", 0)
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
            temp = dest.with_suffix(".part")
            temp.write_bytes(raw)
            temp.replace(dest)
            return ("ok", len(raw))
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            lastError = type(exc).__name__ + str(exc)[:16]
            conn.close()
            local.connection = None
            time.sleep(2 + trial)
    return ("failed " + lastError, 0)


def run(batch):
    tally = collections.Counter()
    size = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i, (status, n) in enumerate(pool.map(dl, batch), 1):
            tally[status] += 1
            size += n
            if i % 60 == 0:
                print(i, tally, size // 1048576, flush=True)
    print(len(batch), tally, size // 1048576, flush=True)
    return tally


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("Limit must be nonnegative")
    p = args.root
    (p / "photos").mkdir(exist_ok=True)
    rows = [
        json.loads(v)
        for v in (p / "sources.ndjson").read_text(encoding="utf8").splitlines()
    ]
    if args.limit:
        rows = rows[: args.limit]
    g = run(rows[:6])
    if g["cached"] + g["ok"] >= 3:
        run(rows[6:])
