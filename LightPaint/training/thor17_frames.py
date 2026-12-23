"""Measure real delivery before reading any reference target.

    python thor17_frames.py ROOT train development

Inputs stream privately to one Node process, one frame at a time. No image,
target, personal identifier or Apollo mask is part of the returned estimates.
Only process successfully cached worker outputs. --partial is for smoke tests.
"""

import argparse
import base64
import json
import subprocess
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

from thor17_data import (
    HERE,
    PLAN,
    PUBLIC,
    SPLITS,
    cv,
    data,
    guard,
    office,
    old,
    pixels,
    require,
    worker,
)
from thor17_panel import load

JS = HERE / "thor17_frame.js"


def implementation():
    files = [
        JS,
        HERE.parent / "lib/thor.js",
        HERE.parent / "lib/surfaces.js",
        HERE.parent / "lib/experience.js",
        HERE.parents[1] / "Apollo/bridge.js",
    ]
    return old.sha({p.name: sha256(p.read_text("utf8").encode()).hexdigest() for p in files})


def verify_frame(path, row, revision, code):
    obj = old.load(path)
    require(
        obj["plan"] == PLAN
        and obj["image"] == row["digest"]
        and obj["worker"] == revision
        and obj["implementation"] == code
        and old.sha(obj["features"]) == obj["fingerprint"],
        "Different prediction record",
    )
    return obj


def frame(proc, rgb, report):
    ok, raw = cv.imencode(".png", cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
    require(ok, "Panel input encoding failed")
    payload = json.dumps(
        dict(pixels=base64.b64encode(raw.tobytes()).decode("ascii"), report=report),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    proc.stdin.write((payload + "\n").encode("utf8"))
    proc.stdin.flush()
    out = proc.stdout.readline()
    require(out and len(out) < 16384, "Invalid application reply")
    return json.loads(out)


def prepare(root, parts, partial=False, limit=None):
    require(PUBLIC not in parts or parts == [PUBLIC], "Do not mix independent images and development")
    require(not (office(root) / "audit.json").exists(), "Final confirmation complete")
    if PUBLIC not in parts:
        require(not (office(root) / "selection.json").exists(), "Completed development")
    revision, code = worker(), implementation()
    folder = office(root)
    cv.setNumThreads(1)
    begin = time.perf_counter()
    n = 0
    with subprocess.Popen(["node", str(JS)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for split in parts:
                rows = data(root, split)
                source = folder / "panel" / split
                dest = folder / "frames" / split
                dest.mkdir(parents=True, exist_ok=True)
                stat = Counter()
                for row in rows:
                    guard()
                    file = row["digest"] + ".json"
                    path = dest / file
                    if path.exists():
                        record = verify_frame(path, row, revision, code)
                    else:
                        if partial and not (source / file).exists():
                            continue
                        if limit is not None and n >= limit:
                            break
                        entry = load(source / file, row, revision)
                        measured = frame(proc, pixels(root, row, split), entry["report"])
                        record = dict(
                            plan=PLAN,
                            image=row["digest"],
                            worker=revision,
                            implementation=code,
                            owner=entry["content"],
                            features=measured,
                            fingerprint=old.sha(measured),
                            seconds=entry["report"]["seconds"],
                            threads=entry["threads"],
                        )
                        tmp = path.with_suffix(".part")
                        old.write(tmp, record)
                        tmp.replace(path)
                        n += 1
                        if n % 50 == 0:
                            print(
                                "Measured",
                                n,
                                "application requests",
                                round(time.perf_counter() - begin, 2),
                                flush=True,
                            )
                    stat[record["features"]["reason"]] += 1
                print(split, sum(stat.values()), "/", len(rows), dict(stat), flush=True)
        finally:
            proc.stdin.close()
    require(proc.returncode == 0, "Local delivery replay failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("parts", nargs="+", choices=(*SPLITS, PUBLIC))
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    prepare(args.root, args.parts, args.partial, args.limit)
