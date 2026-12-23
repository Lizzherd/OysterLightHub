"""Independent SIFT overlap audit on selected RGB frames only.

Runs before scoring. No close pairs are removed or replaced after selection.
If a match is confirmed, leave results quarantined for manual review.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import pyrois_prop_data as src

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "LightPaint" / "training"))
import near_duplicates as nd


def run(root):
    folder = root / "pyrois-lab" / src.DIR
    screen = src.data.read(folder / "screen.json")
    marks = src.data.read(folder / "marks.json")
    choices, _ = src.eligible(root)
    selected = [choices[screen["records"][int(k)]["idx"]] for k in marks]
    lookup = {
        name + "-obs": code for name, code in zip(src.CFG["prior"], src.CFG["exclude"], strict=True)
    }
    lookup.update(src.CFG["reserved"])
    entries = []
    for f, sha in lookup.items():
        rows = src.checked(root / (f + ".ndjson"), sha)
        if "file" not in rows[0]:
            path = root / (f.removesuffix("-obs") + ".ndjson")
            import json

            origins = [json.loads(s) for s in path.read_text("utf8").splitlines() if s]
            for a, b in zip(rows, origins, strict=True):
                if a["id"] != b["id"]:
                    raise ValueError("Manifest misalignment")
                a["file"] = b["file"]
        for row in rows:
            path = (root / row["file"]).resolve()
            if not path.is_relative_to(root.resolve()) or src.data.sha(path) != row["bytesHash"]:
                raise ValueError("Missing or changed previous RGB")
            entries.append({"file": path, "author": row["author"], "work": row["work"]})
    for k in ("work", "author"):
        if {row[k] for row in entries} & {row[k] for row in selected}:
            raise ValueError("Previous group reused")
    total = len(entries)
    entries.extend(selected)
    cv.setNumThreads(1)
    cv.setRNGSeed(6142)
    data = [nd.describe((root, row)) for row in entries]
    counts = Counter()
    for i, j, mirror in nd.candidates(data):
        if i < total:
            continue
        group = "cross" if j < total else "within"
        counts[group + "Candidates"] += 1
        a, b = nd.image(root, entries[i]), nd.image(root, entries[j])
        if nd.compare(cv.flip(a, 1) if mirror else a, b):
            counts[group + "Hits"] += 1
            if not mirror:
                counts[group + "Direct"] += 1
    result = {
        "version": src.CFG["version"],
        "plan": src.PROTOCOL,
        "screened": len(screen["records"]),
        "manifest": screen["stats"],
        "excludedByDetector": screen["omitted"],
        "reservedCount": total,
        "selectedPhotos": len(selected),
        "selectedWorks": len({r["work"] for r in selected}),
        "selectedAuthors": len({r["author"] for r in selected}),
        "authorsOverlap": 0,
        "worksOverlap": 0,
        "method": "After author, work, ID, file and directional 64-bit distance exclusion, test SIFT candidate matches with a second geometric fit. No replacements. Distinct posting accounts need not imply distinct photographers or models.",
        "script": src.digest(Path(__file__)),
        "matcher": src.digest(Path(nd.__file__)),
        "overlap": {
            k: counts[k] for k in ("crossCandidates", "crossHits", "withinCandidates", "withinHits")
        },
    }
    src.data.write(folder / "prop-disjoint.json", result)
    print(
        result["overlap"],
        result["selectedPhotos"],
        result["selectedWorks"],
        result["selectedAuthors"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    run(args.root)
