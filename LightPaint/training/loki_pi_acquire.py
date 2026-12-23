"""Read only selected files from the openly downloadable DiLiGenT-Pi PNG release.

Send HTTP ranges to the official dataset endpoint. Never persist signed
transport URLs, credentials or archive metadata unrelated to this dataset.
Abort on a non-range response rather than accepting the full archive.
"""

import argparse
import http.client
import io
import ssl
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from loki import HERE
from loki_fresh_data import digest, read, require, sha, write

PUBLIC = "https://www.kaggle.com/api/v1/datasets/download/zaiyanyang/diligent-pi?datasetVersionNumber=1"
TOTAL = 8653855542
TAIL = 1048576
TAIL_SHA = "ebe97f786d59241aea4ddbd670fb36f07830d8a11fad7b68669760c9a5fdfe0a"
PREFIX = "DiLiGenT-Pi/DiLiGenT-Pi_release_png/"
AGENT = "OysterLightLab research"
MAXIMUM = 16 * 1024 * 1024


class Span(io.BytesIO):
    """A byte window presented to zipfile at its absolute archive offset."""

    def __init__(self, data, end):
        super().__init__(data)
        self.start = end - len(data)

    def tell(self):
        return super().tell() + self.start

    def seek(self, pos, whence=0):
        if whence == 0:
            pos -= self.start
        return super().seek(pos, whence) + self.start


def body(response, a, b):
    expected = f"bytes {a}-{b}/{TOTAL}"
    require(
        response.status == 206 and response.headers.get("Content-Range") == expected, "Range not served"
    )
    require(0 <= a <= b < TOTAL and b - a + 1 <= MAXIMUM, "Range out of bounds")
    data = response.read(b - a + 2)
    require(len(data) == b - a + 1, "Incomplete data range")
    return data


class Official:
    def __init__(self):
        self.client = None
        self.route = None

    def close(self):
        if self.client:
            self.client.close()
        self.client = None
        self.route = None

    def get(self, a, b):
        require(0 <= a <= b < TOTAL and b - a + 1 <= MAXIMUM, "Oversized request")
        headers = {"User-Agent": AGENT, "Range": f"bytes={a}-{b}"}
        if self.client is None:
            with urlopen(Request(PUBLIC, headers=headers), timeout=40) as response:
                destination = urlsplit(response.geturl())
                require(
                    destination.scheme == "https" and destination.hostname == "storage.googleapis.com",
                    "Unexpected archive host",
                )
                value = body(response, a, b)
                self.client = http.client.HTTPSConnection(
                    destination.hostname, context=ssl.create_default_context(), timeout=38
                )
                self.route = destination.path + ("?" + destination.query if destination.query else "")
                return value
        self.client.request("GET", self.route, headers=headers)
        with self.client.getresponse() as response:
            return body(response, a, b)


LOCK = "a28d05710f8adf7de0956661f19e41805f9e88ad229881e9f312fc17de0225a0"
PLAN = HERE / "loki-pi-plan.json"


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed DiLiGenT-Pi plan")
    if base is not None:
        dest = base / PLAN.name
        if not dest.exists():
            dest.write_bytes(raw)
        require(
            sha(dest.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different test in this workspace"
        )
    plan = read(PLAN)
    require(
        plan["directoryBlockSha256"] == TAIL_SHA and plan["archiveBytes"] == TOTAL, "Different archive"
    )
    return plan


def sources(plan):
    lamps = [start + j for start in plan["starts"] for j in range(5)]
    inputs = plan["inputs"]
    target = [t for t in lamps if t not in inputs]
    require(
        len(set(lamps)) == 25
        and min(lamps) >= 1
        and max(lamps) <= 100
        and len(set(inputs)) == 5
        and len(target) == 20
        and set(inputs).isdisjoint(target),
        "Invalid source split",
    )
    return lamps, inputs, target


def objects(plan):
    entries = [(k, s) for k, names in plan["groups"].items() for s in names]
    require(len({s for _, s in entries}) == 20, "Wrong subject count")
    return entries


def batches(plan, z):
    lamps, _, _ = sources(plan)
    require(len(z.namelist()) == len(set(z.namelist())) == 6300, "Unexpected archive directory")
    ends = {a.filename: b.header_offset for a, b in pairwise(z.infolist())}
    ends[z.infolist()[-1].filename] = z.start_dir
    out = []
    for _, name in objects(plan):
        for start in range(0, len(lamps), 5):
            files = [f"{j:03d}.png" for j in lamps[start : start + 5]]
            if start == 20:
                files += ["filenames.txt", "light_directions.txt", "light_intensities.txt", "mask.png"]
            entries = [z.getinfo(PREFIX + name + "/" + f) for f in files]
            require(
                all(ends[a.filename] == b.header_offset for a, b in pairwise(entries)),
                "Not contiguous",
            )
            first = entries[0].header_offset
            last = ends[entries[-1].filename] - 1
            require(
                0 < last - first + 1 <= MAXIMUM and all(f.file_size <= MAXIMUM for f in entries),
                "Excessive request",
            )
            out.append((name, files, entries, first, last))
    require(
        len(out) == 100 and sum(b - a + 1 for _, _, _, a, b in out) < 800000000,
        "Discovery exceeded budget",
    )
    return out


def atomic(dest, data):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)


def valid(path, info):
    from zlib import crc32

    return (
        path.is_file() and path.stat().st_size == info.file_size and crc32(path.read_bytes()) == info.CRC
    )


def root(base):
    return base / "next-external" / "diligent-pi"


def fetch(base, remote):
    plan = config(base)
    folder = root(base)
    directory = folder / "directory.bin"
    if not directory.is_file():
        data = remote.get(TOTAL - TAIL, TOTAL - 1)
        require(sha(data) == TAIL_SHA, "Unexpected central directory")
        atomic(directory, data)
    require(digest(directory) == TAIL_SHA, "Central directory mismatch")
    records = {}
    received = 0
    with ZipFile(Span(directory.read_bytes(), TOTAL)) as z:
        jobs = batches(plan, z)
        print(
            "Planned requests", len(jobs), "bytes", sum(b - a + 1 for _, _, _, a, b in jobs), flush=True
        )
        for i, (obj, files, entries, a, b) in enumerate(jobs, 1):
            paths = [folder / obj / f for f in files]
            pairs = list(zip(paths, entries, strict=True))
            if not all(valid(p, e) for p, e in pairs):
                data = remote.get(a, b)
                received += len(data)
                z.fp = Span(data, b + 1)
                for p, e in pairs:
                    image = z.read(e)
                    require(len(image) == e.file_size, "Incorrect extracted length")
                    atomic(p, image)
                require(all(valid(p, e) for p, e in pairs), "CRC error")
                print("Complete", i, "of", len(jobs), "received", received, flush=True)
            for path in paths:
                records[object_key(obj, path.name)] = digest(path)
    manifest = {"protocol": LOCK, "source": TAIL_SHA, "files": records}
    target = folder / "receipt.json"
    require(len(records) == 580 and len(set(records.values())) >= 501, "Missing frames")
    if target.exists():
        require(read(target) == manifest, "Different manifest")
    else:
        write(target, manifest)
    return manifest


def object_key(name, file):
    return f"{name}/{file}"


def verify(base):
    plan = config(base)
    folder = root(base)
    meta = read(folder / "receipt.json")
    require(meta["protocol"] == LOCK and meta["source"] == TAIL_SHA, "Wrong acquisition")
    checks = {}
    hashes = set()
    for _, obj in objects(plan):
        for name in [f"{k:03d}.png" for k in sources(plan)[0]] + [
            "filenames.txt",
            "light_directions.txt",
            "light_intensities.txt",
            "mask.png",
        ]:
            key = object_key(obj, name)
            value = digest(folder / obj / name)
            checks[key] = value
            if name[:3].isdigit():
                hashes.add(value)
    require(checks == meta["files"] and len(hashes) == 500, "Changed or duplicate image")
    return meta


def acquire(base):
    study = base / "pi-result.json"
    require(not study.exists(), "Evaluation already sealed")
    client = Official()
    try:
        fetch(base, client)
        check = verify(base)
        print("Verified", len(check["files"]), "files", flush=True)
    except (OSError, http.client.HTTPException) as error:
        # The transient redirect can contain transport tokens. Print only the error category.
        raise SystemExit(
            "Transfer interrupted: " + type(error).__name__ + ". Reuse the same command to resume."
        ) from None
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    acquire(parser.parse_args().base)
