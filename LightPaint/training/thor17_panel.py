"""Cache native Apollo overview worker reports. All outputs stay local.

    python thor17_panel.py ROOT train development --threads 3

Use only after freezing the protocol. Rerun the same command to resume at
the next photograph. The separate audit action requires a signed-off choice.
"""

import argparse
import json
import os
import time
from pathlib import Path

from thor16_panel import official
from thor17_data import (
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


def load(file, row, revision):
    value = old.load(file)
    require(
        value["image"] == row["digest"]
        and value["worker"] == revision
        and value["plan"] == PLAN
        and old.sha(value["report"]) == value["content"],
        "Changed Apollo report",
    )
    return value


def render(panel, engine, rgb):
    ok, raw = cv.imencode(".png", cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
    require(ok, "Cannot transfer input")
    out = panel.process(engine, raw.tobytes(), local_geometry=False)
    require(
        out["format"] == "OysterLightLab/Apollo/1"
        and out["channels"] == ["object", "part", "material"]
        and (out["height"], out["width"]) == rgb.shape[:2]
        and {"ade2", "objects", "material"} <= set(out["devices"]),
        "Unavailable perception model",
    )
    adapters = out["adapters"]
    require(
        not adapters.get("phlegonPixels", 0)
        and not adapters.get("pyroisExperiment")
        and not adapters.get("eous", {}).get("enabled"),
        "Unexpected experimental adapters",
    )
    keep = (
        "format",
        "channels",
        "nodes",
        "materials",
        "width",
        "height",
        "version",
        "signature",
        "mask",
        "devices",
        "adapters",
        "seconds",
    )
    return {k: out[k] for k in keep}


def run(root, splits, threads, limit=None):
    require(1 <= threads <= 3 and (PUBLIC not in splits or splits == [PUBLIC]), "Invalid panel run")
    os.environ["OYSTER_THOR_THREADS"] = str(threads)
    folder = office(root)
    folder.mkdir(exist_ok=True)
    cv.setNumThreads(1)
    revision = worker()
    panel = engine = None
    count = 0
    start = time.perf_counter()
    for split in splits:
        rows = data(root, split)
        dst = folder / "panel" / split
        dst.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(rows):
            guard(engine is None)
            path = dst / (row["digest"] + ".json")
            if path.exists():
                load(path, row, revision)
                continue
            if limit is not None and count >= limit:
                return
            if engine is None:
                panel, engine = official("cpu")
            rgb = pixels(root, row, split)
            require(max(rgb.shape[:2]) <= 1800, "Expected the original overview geometry")
            report = render(panel, engine, rgb)
            item = dict(
                plan=PLAN,
                image=row["digest"],
                worker=revision,
                content=old.sha(report),
                report=report,
                threads=threads,
            )
            tmp = path.with_suffix(".part")
            tmp.write_text(
                json.dumps(item, allow_nan=False, ensure_ascii=False, separators=(",", ":")), "utf8"
            )
            tmp.replace(path)
            count += 1
            if count == 1 or count % 20 == 0 or i + 1 == len(rows):
                print(
                    split,
                    i + 1,
                    "/",
                    len(rows),
                    "new",
                    count,
                    "elapsed",
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
        print("Complete", split, len(rows), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("parts", nargs="+", choices=(*SPLITS, PUBLIC))
    cli.add_argument("--threads", type=int, default=3)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    run(args.root, args.parts, args.threads, args.limit)
