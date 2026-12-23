"""Private, out-of-domain scenery audit from Open Images. This data is never fit.

The normal offline pipeline needs neither this data nor this benchmark.
Run only in a private directory dedicated to the audit. Public metadata,
photographer attributions and image previews stay outside the repository.
"""

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.error
import urllib.request as u
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import cv2 as cv
import numpy as np

EXPECTED = {
    "classes": "84a4373a0efb7fd6d93fe19b0e7ceb6c1b855c233d13b9b78a9a33655c9fdce3",
    "labels": "92ddbdfceb3626e044df5e89100b24f6c22a79c1888a4bddd00a6f231d86d56a",
    "licenses": "ed93a0e121fe345effdfc7359b848dbc64a1ff6778c8c73563157cb500b33a17",
    "extraLabels": "917d3ca8c0a2e09d652fb3148e9264df6117bfcaccf425a60a29b23269487953",
    "extraLicenses": "de55c6b8cbda32a79f4a20f28572d54e9c49d527a4006725675764074a51a36d",
}
SOURCES = {
    "classes": "v7/oidv7-class-descriptions.csv",
    "labels": "v7/oidv7-val-annotations-human-imagelabels.csv",
    "licenses": "2018_04/validation/validation-images-with-rotation.csv",
    "extraLabels": "v7/oidv7-test-annotations-human-imagelabels.csv",
    "extraLicenses": "2018_04/test/test-images-with-rotation.csv",
}
UA = {
    "User-Agent": "OysterLightLab/1.0 (https://github.com/Lizzherd/OysterLightHub; open image lighting audit)"
}


def files(cache):
    for name, path in SOURCES.items():
        dest = cache / (name + ".csv")
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            with (
                u.urlopen(
                    u.Request("https://storage.googleapis.com/openimages/" + path, headers=UA),
                    timeout=30,
                ) as fp,
                tmp.open("wb") as out,
            ):
                while buf := fp.read(2**20):
                    if out.tell() > 260_000_000:
                        raise ValueError("Unexpected size")
                    out.write(buf)
            tmp.replace(dest)
        with dest.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != EXPECTED[name]:
                raise ValueError("Metadata changed. Review the new version.")


def rows(cache, key):
    with (cache / (key + ".csv")).open("r", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


TAGS = {
    "mountain": {"Mountain", "Hill"},
    "rock": {"Rock"},
    "railing": {"Fence", "Guard rail"},
    "structure": {"Bridge (structure)", "Stairs"},
}
OMIT = {
    "Woman",
    "Man",
    "Boy",
    "Girl",
    "People",
    "Person",
    "Cartoon",
    "Toy",
    "Drawing",
    "Illustration",
    "Art",
    "Painting",
    "Sculpture",
    "Doll",
    "Toy vehicle",
    "Painting (art)",
    "Poster",
    "Animal",
    "Bird",
    "Mammal",
    "Reptile",
    "Fish",
    "Dog",
    "Cat",
    "Food",
    "Flower",
    "Insect",
    "Logo",
    "Text",
}
LICENSE = "https://creativecommons.org/licenses/by/2.0/"
LIMITS = {"mountain": 380, "rock": 430, "railing": 430, "structure": 210}


def selected(cache):
    names = {r["LabelName"]: r["DisplayName"] for r in rows(cache, "classes")}
    candidate = []
    for public, labels, licensefile in [
        ("validation", "labels", "licenses"),
        ("test", "extraLabels", "extraLicenses"),
    ]:
        reject = set()
        hits = {}
        for r in rows(cache, labels):
            if r["Confidence"] != "1":
                continue
            oid = r["ImageID"]
            name = names.get(r["LabelName"], "")
            if name in OMIT or name.startswith("Human"):
                reject.add(oid)
            for key, tags in TAGS.items():
                if name in tags:
                    hits.setdefault(oid, set()).add(key)
        for r in rows(cache, licensefile):
            oid = r["ImageID"]
            if oid not in hits or oid in reject or r["License"] != LICENSE or r["Rotation"] != "0.0":
                continue
            if not re.fullmatch("[0-9a-f]{16}", oid) or r["Subset"] != public:
                continue
            if not r["AuthorProfileURL"] or not r["Author"]:
                continue
            if re.search(
                "render|screenshot|painting|poster|cartoon|illustration|game|designed|drawn|print|mosaic|abstract|collage|photomontage|anime|video game|model train|scale model|croquis|doll",
                r["Title"],
                re.IGNORECASE,
            ):
                continue
            owner = r["AuthorProfileURL"].lower().rstrip("/").split("/")[-1]
            author = hashlib.sha256(("open-images-v7/" + owner).encode()).hexdigest()[:20]
            if not owner:
                continue
            provenance = {k: r[k] for k in ["OriginalLandingURL", "Author", "Title", "License"]}
            record = dict(
                id=oid,
                source="Open Images v7",
                file="images/" + oid + ".jpg",
                author=author,
                subset=public,
                work=oid,
            )
            candidate.append((oid, record, provenance, hits[oid]))
    seen = set()
    selection = []
    for key in TAGS:
        count = 0
        for oid, record, provenance, labels in sorted(
            candidate, key=lambda x: hashlib.sha256(("thor-1/" + x[0]).encode()).digest()
        ):
            if key not in labels or record["author"] in seen:
                continue
            seen.add(record["author"])
            selection.append(({**record, "sampling": key}, provenance))
            count += 1
            if count == LIMITS[key]:
                break
    return selection


def write_rows(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def fetch(cache, row, stop):
    if stop.is_set():
        return "stopped"
    path = cache / row["file"]
    if path.exists():
        return "cached"
    location = "https://s3.amazonaws.com/open-images-dataset/{}/{}.jpg".format(row["subset"], row["id"])
    for attempt in range(2):
        if stop.is_set():
            return "stopped"
        try:
            with u.urlopen(u.Request(location, headers=UA), timeout=18) as response:
                data = response.read(3_200_001)
            if not data.startswith(b"\xff\xd8\xff") or len(data) > 3_200_000:
                return "format"
            image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
            if image is None or min(image.shape[:2]) < 180:
                return "small"
            h, w = image.shape[:2]
            if max(h / w, w / h) > 2.5:
                return "aspect"
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return "saved"
        except urllib.error.HTTPError as error:
            if error.code in [401, 403, 429]:
                stop.set()
                raise
            if error.code < 500:
                return "http"
        except (OSError, cv.error):
            pass
        time.sleep(1.25)
    return "failed"


def acquire(cache, index_only=False):
    files(cache)
    selection = selected(cache)
    if len(selection) > 1450:
        raise ValueError("External sample size exceeds the study plan")
    (cache / "images").mkdir(exist_ok=True)
    write_rows(cache / "candidates.ndjson", (r for r, _ in selection))
    write_rows(cache / "attribution.ndjson", ({"id": r["id"], **v} for r, v in selection))
    print("Selected", len(selection), Counter(r["sampling"] for r, _ in selection), flush=True)
    if index_only:
        return
    count = Counter()
    stop = Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, status in enumerate(pool.map(lambda z: fetch(cache, z[0], stop), selection), 1):
            count[status] += 1
            if i % 100 == 0 or i == len(selection):
                print(i, count, flush=True)
    write_rows(cache / "photos.ndjson", (r for r, _ in selection if (cache / r["file"]).is_file()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["index", "fetch"])
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    acquire(args.cache, args.action == "index")


if __name__ == "__main__":
    main()
