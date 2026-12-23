"""Independently indexed OpenSurfaces follow-up. Exclude all previous authors."""

import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from . import phlegon_opensurfaces as original
else:
    import phlegon_opensurfaces as original


def select(rows, used, limit=300):
    seen = {r["uid"] for r in used}
    known = {r["id"] for r in used}
    results = []
    for item in sorted(
        rows,
        key=lambda row: (
            -min(4, len({v["key"] for v in row["shapes"]})),
            original.rank("fresh-os-2.2/" + str(row["id"])),
        ),
    ):
        if item["uid"] in seen or item["id"] in known:
            continue
        seen.add(item["uid"])
        known.add(item["id"])
        results.append(dict(item, split="fresh"))
        if len(results) >= limit:
            break
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    base = args.base / "sources.ndjson"
    previous = [json.loads(line) for line in base.read_text("utf8").splitlines()]
    assert Counter(p["split"] for p in previous) == {
        "train": 700,
        "dev": 240,
        "audit": 400,
    }
    samples = select(
        original.collect(args.base / "opensurfaces-release-0.zip"), previous
    )
    with (args.out / "sources.ndjson").open("x", encoding="utf8") as out:
        for row in samples:
            print(json.dumps(row, separators=(",", ":"), ensure_ascii=True), file=out)
    print(len(samples), "independent authors")


if __name__ == "__main__":
    main()
