"""Freeze only membership and image identity. No scene scoring or manual masks."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image
from thor17_data import PLAN, cv, guard, office, old, require
from thor17_source import cohort
from thor17_stream import CONFIG, LICENSE, TRANSFER

# isort: split
from thor14_index import previous, signature
from thor15_data import archive, check_new


def history(root):
    index, summary = previous(root)
    summary["extension"] = check_new(root, index)["images"]
    extra = set()
    for location in ("prospective", "supplement"):
        for path in sorted((root / "thor15" / location).glob("*/identity.ndjson")):
            for item in old.records(path):
                index.add((item["bytesHash"], "", int(item["hash"], 16), int(item["mirror"], 16)))
                extra.add(item["bytesHash"])
    summary["additionalLedger"] = len(extra)
    # Read only source picture bytes, never targets or stored predictions.
    tail, newer, first, base = archive(root / "thor15")
    for n, name in enumerate(first + tail):
        if n % 250 == 0:
            guard()
        raw = base("images/training/" + name + ".jpg") if n < len(first) else newer(name)
        index.add(signature(raw)[0])
        if n and n % 5000 == 0:
            print("Compared earlier public identities", n, flush=True)
    summary["trainingADE"] = len(first) + len(tail)
    return index, summary


def profile_key(profile):
    origin = urlsplit(profile)
    user = origin.path.rstrip("/").split("/")[-1].lower()
    require(
        origin.scheme == "https"
        and origin.hostname in ("www.flickr.com", "flickr.com")
        and origin.path.startswith("/people/")
        and user,
        "Unknown credit profile",
    )
    return sha256(("open-images-v7/" + user).encode()).hexdigest()[:20]


def supplement(root):
    """Deduplicate public metadata only. Too few authors to download or score."""
    folder = office(root) / "transfer"
    labels = old.load(folder / "labels-stream.json")
    meta = old.load(folder / "metadata-stream.json")
    for kind, record in (("labels", labels), ("metadata", meta)):
        cfg = CONFIG["sources"][kind]
        require(
            record["plan"] == TRANSFER
            and record["source"] == cfg
            and record["offset"] == cfg[1]
            and not record["tail"],
            "Incomplete metadata scan",
        )
    require(meta["prior"] == old.sha(labels["hits"]), "Mixed supplemental releases")
    batch = old.load(folder / "source.json")
    require(batch["plan"] == TRANSFER and len(labels["hits"]) < 20, "Independent review required")
    previous_rows = list(old.records(root / "thor-next/candidates.ndjson"))
    credited = {r["author"] for r in previous_rows}
    prior = {r["id"] for r in previous_rows}
    seen = set()
    accepted = []
    repeated = 0
    for row in batch["images"]:
        key = row["id"]
        require(
            key in labels["hits"]
            and row == meta["hits"][key]
            and row["terms"] == LICENSE
            and row["credit"]
            and row["page"],
            "Inconsistent public credits",
        )
        author = profile_key(row["profile"])
        require(author not in seen, "Unexpected repeated profile")
        seen.add(author)
        if author in credited or key in prior:
            repeated += 1
        else:
            accepted.append(row)
    stats = dict(
        labels=len(labels["hits"]),
        credited=len(meta["hits"]),
        authors=len(seen),
        selected=len(batch["images"]),
        urban=sum(r["urban"] for r in batch["images"]),
    )
    require(stats == batch["stats"], "Transfer summary differs")
    stats.update(
        priorAuthors=repeated,
        remainingAuthors=len(accepted),
        remainingUrban=sum(r["urban"] for r in accepted),
        photosDownloaded=0,
    )
    return dict(plan=TRANSFER, source=old.sha(batch), images=accepted, stats=stats)


def check(root):
    cv.setNumThreads(1)
    guard()
    folder = office(root)
    require(not (folder / "selection.json").exists(), "A decision is already sealed")
    source = old.load(folder / "source.json")
    preset = cohort(folder)
    require(source["plan"] == PLAN and len(preset) == len(source["images"]), "Different COCO release")
    extra = supplement(root)
    support = folder / "transfer" / "independent.json"
    if support.exists():
        require(old.load(support) == extra, "Transfer membership changed")
    else:
        old.write(support, extra)
    previous_index, info = history(root)
    accepted = []
    excluded = Counter()
    for row, record in zip(source["images"], preset, strict=True):
        require(all(row[k] == v for k, v in record.items()), "Manifest was edited")
        if row.get("missing"):
            excluded["missing"] += 1
            continue
        file = (root / row["image"]["file"]).resolve()
        require(
            file.parent == folder / "images" and file.name == f"{row['id']:012d}.jpg",
            "Unexpected source path",
        )
        raw = file.read_bytes()
        require(sha256(raw).hexdigest() == row["digest"], "Source bytes changed")
        try:
            with Image.open(BytesIO(raw)) as image:
                w, h = image.size
                if image.getexif().get(274, 1) != 1 or w != row["width"] or h != row["height"]:
                    excluded["orientation"] += 1
                    continue
                image.verify()
        except OSError:
            excluded["corrupt"] += 1
            continue
        key, shape = signature(raw)
        require(shape == (h, w), "Decoding changed the image geometry")
        failed = previous_index.contains(key)
        if failed:
            excluded[failed] += 1
            continue
        previous_index.add(key)
        accepted.append(row)
    summary = dict(
        planned=len(preset),
        eligible=len(accepted),
        excluded=dict(excluded),
        largerPerson=sum(row["largestPerson"] >= 0.07 for row in accepted),
        checked={k: v for k, v in info.items() if isinstance(v, int)},
        licenses=dict(Counter(str(r["license"]) for r in accepted)),
    )
    frozen = dict(
        plan=PLAN, source=old.sha(source), transfer=old.sha(extra), summary=summary, images=accepted
    )
    path = folder / "independent.json"
    if path.exists():
        require(old.load(path) == frozen, "Membership was already fixed")
    else:
        old.write(path, frozen)
    print("Frozen population", summary, "digest", old.sha(frozen), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    check(cli.parse_args().root)
