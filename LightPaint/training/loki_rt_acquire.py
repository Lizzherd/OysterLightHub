"""Collect only the declared DiLiGenRT physical grid from its public ZIP.

Do not save entire downloads, signed routes or third-party executable files.
Use the Kaggle v1 archive's central directory and bounded ZIP records only.
"""

import argparse
import http.client
import ssl
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from loki import HERE
from loki_fresh_data import digest, read, require, sha, write
from loki_pi_acquire import AGENT, MAXIMUM, Span, atomic, sources, valid

PUBLIC = "https://www.kaggle.com/api/v1/datasets/download/zaiyanyang/diligentrt?datasetVersionNumber=1"
TOTAL = 12663578272
TAIL = 1048576
TAIL_SHA = "a267c459f6e3763855f6abd70071822353110e76a9d80ad2dd315da6b05f37ac"
LOCK = "2afcaf37686633fc35ca6d881aaf51441a0278f44640ca78d43950797289128a"
PLAN = HERE / "loki-rt-plan.json"
PREFIX = "DiLiGenRT_dataset_release/imgs_"
META = ["filenames.txt", "light_directions.txt", "light_intensities.txt", "mask.png"]


def body(r, a, b):
    require(0 <= a <= b < TOTAL and 0 < b - a + 1 <= MAXIMUM, "Oversized or invalid request")
    require(
        r.status == 206 and r.headers.get("Content-Range") == f"bytes {a}-{b}/{TOTAL}",
        "Official range response required",
    )
    value = r.read(b - a + 2)
    require(len(value) == b - a + 1, "Missing or excess data")
    return value


class Source:
    """Reuse the official TLS connection while its public archive is active."""

    def __init__(self):
        self.conn = None
        self.path = None

    def close(self):
        if self.conn:
            self.conn.close()
        self.conn, self.path = None, None

    def get(self, a, b):
        require(0 <= a <= b < TOTAL and b - a + 1 <= MAXIMUM, "Invalid request")
        headers = {"User-Agent": AGENT, "Range": f"bytes={a}-{b}"}
        if self.conn is None:
            with urlopen(Request(PUBLIC, headers=headers), timeout=35) as r:
                u = urlsplit(r.geturl())
                require(
                    u.scheme == "https" and u.hostname == "storage.googleapis.com", "Unexpected origin"
                )
                data = body(r, a, b)
                self.conn = http.client.HTTPSConnection(
                    u.hostname, context=ssl.create_default_context(), timeout=40
                )
                self.path = u.path + ("?" + u.query if u.query else "")
                return data
        self.conn.request("GET", self.path, headers=headers)
        with self.conn.getresponse() as r:
            return body(r, a, b)


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed RT plan")
    if base is not None:
        cp = base / PLAN.name
        if not cp.exists():
            atomic(cp, raw)
        require(sha(cp.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different RT study")
    cfg = read(PLAN)
    require(cfg["directoryBlockSha256"] == TAIL_SHA and cfg["archiveBytes"] == TOTAL, "Different release")
    return cfg


def objects(plan):
    cells = [(t, r, f"T{t}R{r}") for t in plan["translucencyCodes"] for r in plan["gritCodes"]]
    require(
        len({v[2] for v in cells}) == len(cells) == 9 and plan["pilot"] not in [c[2] for c in cells],
        "Unexpected grid",
    )
    return cells


def parts(plan):
    selected = sources(plan)[0]
    for i in range(0, 25, 5):
        yield [f"{v:03d}.png" for v in selected[i : i + 5]] + (META if i == 20 else [])


def batches(plan, z):
    require(len(z.infolist()) == len(set(z.namelist())) == 5616, "Wrong directory")
    ends = {a.filename: b.header_offset for a, b in pairwise(z.infolist())}
    ends[z.infolist()[-1].filename] = z.start_dir
    jobs = []
    for _, _, obj in objects(plan):
        for names in parts(plan):
            entries = [z.getinfo(PREFIX + obj + "/" + f) for f in names]
            require(
                all(ends[a.filename] == b.header_offset for a, b in pairwise(entries)),
                "Non-contiguous records",
            )
            start = entries[0].header_offset
            stop = ends[entries[-1].filename] - 1
            require(
                0 < stop - start + 1 <= MAXIMUM and all(0 < e.file_size <= MAXIMUM for e in entries),
                "Invalid size",
            )
            jobs.append((obj, names, entries, start, stop))
    require(
        len(jobs) == 45 and sum(b - a + 1 for _, _, _, a, b in jobs) == plan["rangeBytes"] <= 600000000,
        "Size exceeds plan",
    )
    return jobs


def root(base):
    return base / "next-external" / "diligent-rt"


def fetch(base, remote):
    plan = config(base)
    folder = root(base)
    directory = folder / "directory.bin"
    if not directory.exists():
        data = remote.get(TOTAL - TAIL, TOTAL - 1)
        require(sha(data) == TAIL_SHA, "Incorrect archive directory")
        atomic(directory, data)
    require(digest(directory) == TAIL_SHA, "Changed directory")
    files = {}
    with ZipFile(Span(directory.read_bytes(), TOTAL)) as z:
        jobs = batches(plan, z)
        print("Planned", len(jobs), "chunks,", plan["rangeBytes"], "bytes", flush=True)
        for i, (obj, names, entries, a, b) in enumerate(jobs, 1):
            pairs = [(folder / obj / name, e) for name, e in zip(names, entries, strict=True)]
            if not all(valid(f, e) for f, e in pairs):
                data = remote.get(a, b)
                z.fp = Span(data, b + 1)
                for f, e in pairs:
                    atomic(f, z.read(e))
                    require(valid(f, e), "Local CRC mismatch")
                print("Complete", i, "of", len(jobs), flush=True)
            for path, _ in pairs:
                files[obj + "/" + path.name] = digest(path)
    target = folder / "receipt.json"
    result = {"protocol": LOCK, "source": TAIL_SHA, "files": files}
    if target.exists():
        require(read(target) == result, "Archive content changed")
    else:
        write(target, result)


def verify(base):
    folder = root(base)
    plan = config(base)
    meta = read(folder / "receipt.json")
    require(meta["protocol"] == LOCK and meta["source"] == TAIL_SHA, "Untrusted acquisition")
    expected = {}
    photos = set()
    for _, _, obj in objects(plan):
        for batch in parts(plan):
            for name in batch:
                value = digest(folder / obj / name)
                expected[obj + "/" + name] = value
                if name not in META:
                    photos.add(value)
    require(
        expected == meta["files"] and len(photos) == 225 and len(expected) == 261,
        "Changed or missing files",
    )
    return meta


def acquire(base):
    require(not (base / "rt-result.json").exists(), "Study sealed")
    client = Source()
    try:
        fetch(base, client)
        print("Verified", len(verify(base)["files"]), "files")
    except (OSError, http.client.HTTPException) as exc:
        raise SystemExit(
            "Transfer paused: " + type(exc).__name__ + ". Repeat the command to resume."
        ) from None
    finally:
        client.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    acquire(p.parse_args().base)
