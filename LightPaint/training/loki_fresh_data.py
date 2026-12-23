"""Retrieve the pinned, public CC BY SyncLight-real and OpenIllumination study subsets.

Input downloads stay in the research folder. The scripts never fetch code.
No login, access tokens, photo paths, extra archives or held-out tests needed.
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SL = "https://huggingface.co/datasets/davidserra9/synclight/resolve/8067588dc4ee901b805c3813d234a661973f8e71/"
OI = "https://huggingface.co/datasets/OpenIllumination/OpenIllumination/resolve/006beced878d3fb7187ded8e20ee63d9c5020fcb/"
CATALOG = "https://oppo-us-research.github.io/OpenIllumination/data_olat.json"
SL_DIGEST = "a4d5d8c557a18a09ef8a30cd465e51f3d98635c07294553939247a6d9e64c61d"
OI_DIGEST = "93747b968e2f6ffb8977209a0bd2cd506a4ea70e821040000b5dd1c18a100bf9"
OBJECTS = {
    4: "fabric",
    5: "fabric",
    6: "plastic",
    7: "wicker",
    8: "painted",
    10: "fabric",
    11: "painted",
    12: "foliage",
    13: "fabric",
    16: "fabric",
    18: "fabric",
    19: "paper",
    20: "paper",
}
CAMERAS = ("A4", "C1")
SEED = "OysterLightLab/Loki/OLAT/01"
CHUNK = 1024 * 1024


def require(condition, why):
    if not condition:
        raise ValueError(why)


def sha(x):
    return sha256(x).hexdigest()


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        while x := f.read(CHUNK):
            h.update(x)
    return h.hexdigest()


def write(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(
        (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf8")
    )
    temp.replace(path)


def read(path):
    return json.loads(path.read_text("utf8"))


def room_list(base):
    path = base / "sl-manifest.jsonl"
    require(digest(path) == SL_DIGEST, "Changed SyncLight manifest")
    items = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    available = [
        r for r in items if r["source"] == "real" and r["split"] == "train" and r["scene"] != "scene35"
    ]
    require(len(available) == 34, "Expected 34 unseen room captures after pilot")
    for r in available:
        require(
            r["path"] == "real/train/" + r["scene"] + ".tar" and r["scene"][5:].isdigit(),
            "Unexpected room path",
        )
    return available


def object_list(base):
    path = base / "catalog.json"
    require(digest(path) == OI_DIGEST, "Changed OLAT catalog")
    items = []
    for r in read(path)["obj_list"]:
        i = r["id"]
        if i not in OBJECTS:
            continue
        require(r["material"].lower().replace("plant", "foliage") == OBJECTS[i], "Unexpected material")
        require(
            r["data_name"].startswith(f"obj_{i:02d}_") and r["data_name"].replace("_", "").isalnum(),
            "Unexpected object name",
        )
        items.append(r)
    require(len(items) == len(OBJECTS), "Missing OLAT object")
    return items


def packets():
    # Identical light sets across all subjects and views avoid object-specific
    # changes in the distribution of source and response positions.
    perm = sorted(range(142), key=lambda k: sha((SEED + "/" + str(k)).encode("utf8")))
    return [(perm[j : j + 5], perm[j + 5 : j + 25]) for j in (0, 25)]


def image_path(name, cam, index):
    if index is None:
        return f"OLAT/{name}/output/obj_masks/{cam}.png"
    return f"OLAT/{name}/Lights/{index:03d}/raw_undistorted/{cam}.jpg"


def requests_for(base, kind):
    if kind == "rooms":
        for row in room_list(base):
            yield row["path"], SL + row["path"], row["sha256"], row["bytes"]
    elif kind == "objects":
        lights = [j for x, y in packets() for j in x + y]
        for item in object_list(base):
            for cam in CAMERAS:
                for i in [None, *lights]:
                    path = image_path(item["data_name"], cam, i)
                    yield path, OI + path, None, 2 * CHUNK


def complete(path, relative):
    # A few HTTP servers close early even when no length was advertised.
    # Refuse a partly decoded photograph rather than measuring a gray band.
    if relative.endswith(".jpg"):
        end = b"\xff\xd9"
    elif relative.endswith(".png"):
        end = b"IEND\xaeB\x60\x82"
    else:
        return True
    if path.stat().st_size < len(end):
        return False
    with path.open("rb") as f:
        f.seek(-len(end), 2)
        return f.read(len(end)) == end


def retrieve(base, job):
    relative, url, pinned, size = job
    path = base / relative
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file() and not complete(path, relative):
        partial = path.with_suffix(".partial." + digest(path)[:12])
        require(not partial.exists(), "Repeated incomplete photo")
        path.rename(partial)
    if path.exists():
        file_hash = digest(path)
        if pinned:
            require(file_hash == pinned, "Mismatched cached download")
        require(0 < path.stat().st_size <= size, "Invalid cached download length")
        return {"path": relative, "sha256": file_hash, "bytes": path.stat().st_size}
    lock = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": "OysterLightLab-open-research/1.0"})
            h = sha256()
            total = 0
            with urlopen(request, timeout=95) as source, lock.open("wb") as output:
                require(getattr(source, "status", None) == 200, "HTTP did not return the full asset")
                require(
                    "text/html" not in (source.headers.get("Content-Type") or ""), "Not a published file"
                )
                declared = source.headers.get("Content-Length")
                while block := source.read(CHUNK):
                    if total == 0:
                        if relative.endswith(".png"):
                            require(block.startswith(b"\x89PNG"), "Expected PNG mask")
                        if relative.endswith(".jpg"):
                            require(block.startswith(b"\xff\xd8"), "Expected JPEG light")
                    total += len(block)
                    require(total <= size, "Asset above declared budget")
                    h.update(block)
                    output.write(block)
                if declared and declared.isdigit() and total != int(declared):
                    raise OSError("Interrupted file transfer")
            if not complete(lock, relative):
                raise OSError("Incomplete image footer")
            if pinned:
                require(h.hexdigest() == pinned, "Corrupted file")
            require(total > 0, "Empty asset")
            lock.replace(path)
            return {"path": relative, "sha256": h.hexdigest(), "bytes": total}
        except HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = e.headers.get("Retry-After")
            time.sleep(
                int(delay) if delay and delay.isdigit() else (320 if e.code == 429 else 4 * 2**attempt)
            )
        except (TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(3 * 2**attempt)


def fetch(base, kind):
    base.mkdir(exist_ok=True, parents=True)
    if kind == "rooms":
        retrieve(base, ("sl-manifest.jsonl", SL + "metadata/manifest.jsonl", SL_DIGEST, 150000))
    else:
        retrieve(base, ("catalog.json", CATALOG, OI_DIGEST, 3000))
    jobs = list(requests_for(base, kind))
    require(sum(t[3] for t in jobs) < 5_500_000_000, "Unexpected download volume")
    meter = base / (kind + "-progress.json")
    lock = threading.Lock()
    done = []
    failed = []
    stopped = threading.Event()
    consecutive_errors = 0

    def run(job):
        nonlocal consecutive_errors
        if stopped.is_set() and not (base / job[0]).is_file():
            with lock:
                failed.append(job[0])
            return
        try:
            item = retrieve(base, job)
        except (ValueError, OSError, HTTPError) as e:
            print("Download interrupted", job[0], str(e)[:70], flush=True)
            with lock:
                failed.append(job[0])
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    stopped.set()
            return
        with lock:
            consecutive_errors = 0
            done.append(item)
            if kind == "rooms" or len(done) % 25 == 0 or len(done) == len(jobs):
                status = {
                    "received": len(done),
                    "planned": len(jobs),
                    "bytes": sum(x["bytes"] for x in done),
                    "failed": len(failed),
                }
                print(kind, status, flush=True)
                write(meter, status)

    with ThreadPoolExecutor(max_workers=1 if kind == "rooms" else 2) as pool:
        list(pool.map(run, jobs))
    write(base / (kind + "-retry.json"), sorted(failed))
    write(
        meter,
        {
            "planned": len(jobs),
            "received": len(done),
            "bytes": sum(x["bytes"] for x in done),
            "failed": len(failed),
        },
    )
    require(len(done) == len(jobs) and not failed, "Incomplete data. Check source and rerun to resume.")
    report = sorted(done, key=lambda x: x["path"])
    write(base / (kind + "-manifest.json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("rooms", "objects"))
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    fetch(args.cache, args.kind)
