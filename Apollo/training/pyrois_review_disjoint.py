"""Read-only duplicate audit across all prior screens and reserved material.

The new 136 photos have already been selected. No substitutions, removals or
public per-image records. Candidate SIFT matches require a geometric review.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import pyrois_review_capture as cap
from pyrois_prop_disjoint import nd
from pyrois_review_data import CFG, DIR, LOCK, data, digest, parent


def reservations(root):
    lookup = {
        k + "-obs": v for k, v in zip(parent.CFG["prior"], parent.CFG["exclude"], strict=True)
    }
    lookup.update(parent.CFG["reserved"])
    for key, sha in lookup.items():
        rows = parent.checked(root / (key + ".ndjson"), sha)
        if "file" not in rows[0]:
            origins = root / (key.removesuffix("-obs") + ".ndjson")
            originals = [json.loads(s) for s in origins.read_text("utf8").splitlines() if s]
            for a, b in zip(rows, originals, strict=True):
                if a["id"] != b["id"]:
                    raise ValueError("Manifest misalignment")
                a["file"] = b["file"]
        for row in rows:
            path = (root / row["file"]).resolve()
            if not path.is_relative_to(root.resolve()) or data.sha(path) != row["bytesHash"]:
                raise ValueError("Missing or changed reserved RGB")
            yield {
                "file": path,
                "author": row["author"],
                "work": row["work"],
                "sha": row["bytesHash"],
            }


def run(root):
    cv.setNumThreads(1)
    cv.setRNGSeed(6142)
    folder = root / "pyrois-lab" / DIR
    screen = data.read(folder / "screen.json")
    labels = data.read(folder / "labels.json")
    # Verify every image digest independently of the inference cache.
    checked = [(ex["sha"], ex["reference"]) for ex in cap.marked(root)]
    pool, _ = parent.eligible(root)
    first = pool[: CFG["first"]]
    prior = {row["author"] for row in first}
    available = [r for r in pool[len(first) :] if r["author"] not in prior]
    source = [{**r, "author": available[r["id"]]["author"]} for r in screen["rows"]]
    order = cap.select(source, labels)
    if checked != [(source[i]["sha"], labels[i]) for i in order]:
        raise ValueError("Different selection on replay")
    selected = [available[source[i]["id"]] for i in order]
    previous = list(reservations(root))
    n = len(previous)
    entries = previous + first
    for key in ("author", "work", "sha"):
        if {r[key] for r in entries} & {r[key] for r in selected}:
            raise ValueError("Earlier screen or reservation reused")
    for r in first:
        if data.sha(r["file"]) != r["sha"]:
            raise ValueError("Earlier screen changed")
    start = len(entries)
    entries.extend(selected)
    prints = []
    for i, r in enumerate(entries):
        prints.append(nd.describe((root, r)))
        if (i + 1) % 500 == 0:
            print(i + 1, "scenes checked", flush=True)
    counter = Counter()
    for i, j, mirror in nd.candidates(prints):
        if i < start:
            continue
        group = "cross" if j < start else "within"
        counter[group + "Candidates"] += 1
        a, b = nd.image(root, entries[i]), nd.image(root, entries[j])
        if nd.compare(cv.flip(a, 1) if mirror else a, b):
            counter[group + "Hits"] += 1
    result = {
        "version": CFG["version"],
        "plan": LOCK,
        "reserved": n,
        "oldScreened": len(first),
        "oldScreenedAccounts": len(prior),
        "remaining": len(available),
        "remainingAccounts": len({r["author"] for r in available}),
        "excluded": {k: screen[k] for k in ("small", "missing")},
        "eligible": screen["usable"],
        "ambiguous": labels.count("?"),
        "visualTargets": sum(labels.count(k) for k in range(1, 5)),
        "visualControls": labels.count(0),
        "selectedPhotos": len(selected),
        "selectedWorks": len({r["work"] for r in selected}),
        "selectedAccounts": len({r["author"] for r in selected}),
        "accountOverlap": 0,
        "workOverlap": 0,
        "method": "Prescreen by author, post, image ID, bytes and directional dHash. SIFT and luminance candidates incl. mirror, then affine and overlap checks against all prior and reserved frames. No replacement. Shared people under other posting accounts remain possible.",
        "script": digest(Path(__file__)),
        "matcher": digest(Path(nd.__file__)),
        "overlap": {
            k: counter[k]
            for k in ("crossCandidates", "crossHits", "withinCandidates", "withinHits")
        },
    }
    data.write(folder / "review-disjoint.json", result)
    print(result["overlap"], result["selectedPhotos"], result["selectedAccounts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
