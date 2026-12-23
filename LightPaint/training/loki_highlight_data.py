"""Retrieve public Middlebury data for the sealed Loki highlight transfer audit."""

import argparse
from pathlib import Path
from zipfile import ZipFile, is_zipfile

from loki_fresh_data import digest, read, require, retrieve, sha, write

STUDY = Path(__file__).with_name("loki-highlight-plan.json")
LOCK = "6a499c3ed63684f6818b619f18cd11fbd94324945fbe8e1a59240dfcbc36eedf"
PUBLIC = "https://vision.middlebury.edu/stereo/data/"


def config(base):
    plan = STUDY.read_bytes().replace(b"\r\n", b"\n")
    require(sha(plan) == LOCK, "Changed highlight protocol")
    base.mkdir(exist_ok=True, parents=True)
    log = base / "highlight-protocol.json"
    if not log.exists():
        log.write_bytes(plan)
    require(sha(log.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Changed protocol receipt")
    return read(log)


def jobs(plan):
    for y, scenes in plan["collections"].items():
        for scene in scenes:
            require(scene.isalnum(), "Unsupported record")
            year = int(y)
            if year < 2010:
                paths = [f"ThirdSize/zip-2views/{scene}-2views-3illum-3exp.zip"]
                size = 9_000_000
            elif year == 2014:
                paths = [f"datasets/{scene}-imperfect/{image}.png" for image in ("im1", "im1L")]
                size = 16_000_000
            else:
                require(year == 2021, "Unexpected series")
                paths = [f"zip/ambient-{scene}.zip"]
                size = 320_000_000
            for path in paths:
                suffix = f"scenes{year}/" + path
                yield year, scene, ("middlebury/" + suffix, PUBLIC + suffix, None, size)


def fetch(base):
    plan = config(base)
    pending = list(jobs(plan))
    require(len(pending) == 86 and sum(t[2][-1] for t in pending) < 4_600_000_000, "Dataset expanded")
    ok = []
    for year, scene, job in pending:
        cached = base / job[0]
        if cached.suffix == ".zip" and cached.is_file() and not is_zipfile(cached):
            # Preserve the partial transfer and retry only this public asset.
            incomplete = cached.with_suffix(".partial." + digest(cached)[:12])
            if incomplete.exists():
                raise ValueError("The server repeatedly sent the same incomplete archive")
            cached.rename(incomplete)
        record = retrieve(base, job)
        path = base / record["path"]
        if path.suffix == ".zip":
            with ZipFile(path) as z:
                require(1 <= len(z.namelist()) <= 1500, "Invalid ZIP payload")
        else:
            with path.open("rb") as f:
                require(f.read(4) == b"\x89PNG", "Expected PNG")
        ok.append({"year": year, "capture": scene, **record})
        meter = {"planned": len(pending), "received": len(ok), "bytes": sum(r["bytes"] for r in ok)}
        write(base / "highlight-progress.json", meter)
        if len(ok) % 5 == 0 or year == 2021:
            print(scene, meter, flush=True)
    write(base / "highlight-manifest.json", ok)


def manifest(base):
    plan = config(base)
    manifest = read(base / "highlight-manifest.json")
    for (year, scene, (path, _, _, _)), line in zip(jobs(plan), manifest, strict=True):
        require(
            line["path"] == path and line["capture"] == scene and line["year"] == year, "Changed manifest"
        )
        require(digest(base / path) == line["sha256"], "Changed published file")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    fetch(parser.parse_args().base)
