"""A sealed split for Thor's building experiment. Never modify earlier study files."""

import os
from collections import Counter
from hashlib import sha256
from pathlib import Path

from thor16_cache import cos_pixels, portrait_assignments
from thor16_data import HERE, cv, np, old, require, verify
from thor16_panel import revision

PLAN = "5235f7d44bce75a9855a8bba605884df411cd6ebd29d8e68b630d698d4f2a1d4"
PUBLIC = "audit"
SPLITS = ("train", "development")
SPEC = old.load(HERE / "thor17_plan.json")
require(old.sha(SPEC) == PLAN, "Changed registered design")


def office(root):
    p = (root / "thor17").resolve()
    require(
        not p.is_relative_to(HERE.parents[1]) and p.parent == root.resolve(),
        "Private directory required",
    )
    return p


def memory():
    if os.name == "nt":
        import ctypes

        values = (ctypes.c_uint64 * 8)()
        values[0] = ctypes.sizeof(values)
        require(
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(values)), "Unknown memory status"
        )
        return values[2]
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def guard(start=False):
    if memory() < (8.5 if start else 5.7) * 2**30:
        raise SystemExit(75)


def images(root):
    previous = verify(root)["portrait"]
    selected = portrait_assignments(previous["train"])["building"]
    result = {}
    authors, works, hashes = set(), set(), set()
    for split in SPLITS:
        selected_rows = [
            row
            for row in previous[split]
            if "building" in row["labels"]
            and row["image"]["source"] in ("mys", "dy", "xhs")
            and (split != "train" or row["digest"] in selected)
        ]
        wanted = SPEC["population"][split]
        pubs = {row["image"]["author"] for row in selected_rows}
        posts = {row["image"]["work"] for row in selected_rows}
        ids = [row["digest"] for row in selected_rows]
        require(
            not pubs & authors and not posts & works and not hashes.intersection(ids), "Training leakage"
        )
        require(
            len(selected_rows) == len(set(ids)) == wanted["images"]
            and len(pubs) == wanted["publishers"]
            and old.sha(ids) == wanted["digest"],
            "Different development population",
        )
        authors |= pubs
        works |= posts
        hashes.update(ids)
        result[split] = selected_rows
    return result


def screen(row):
    """The panel runner has no reference mask, author, scene score or target."""
    return dict(
        digest=row["digest"],
        image={k: row["image"][k] for k in ("file", "crop", "quarterTurns") if k in row["image"]},
    )


def data(root, split):
    if split in SPLITS:
        return [screen(r) for r in images(root)[split]]
    require(split == PUBLIC, "No such split")
    return [screen(r) for r in authorized(root)["images"]]


def authorized(root):
    """Check the acquired development result and immutable roster before any audit reads."""
    from thor17_evaluate import ORDER, decide, verify_score
    from thor17_frames import implementation

    folder = office(root)
    require(not (folder / "audit.json").exists(), "Confirmation has already been recorded")
    lock = old.load(folder / "selection.json")
    report = old.load(folder / "development.json")
    winner = lock["selected"]
    require(
        lock["plan"] == report["plan"] == PLAN
        and lock["development"] == old.sha(report)
        and report["worker"] == worker()
        and report["implementation"] == implementation()
        and winner == report["selected"] == decide(report["candidates"])
        and winner in ORDER,
        "No positive development decision",
    )
    verify_score(report["development"], report["candidates"][winner], "dev")
    if winner in ("constant", "adaptive"):
        require(
            report["training"]["active"] >= SPEC["training"]["activeMinimum"]
            and old.sha(old.load(folder / (winner + ".json")))
            == lock["winner"]
            == report["fitted"][winner]["digest"],
            "Missing calibrated winner",
        )
    else:
        require(lock["winner"] is None, "Unexpected learned weights")
    roster = old.load(folder / "independent.json")
    require(
        old.sha(roster) == lock["population"] == report["population"]
        and roster["plan"] == PLAN
        and roster["summary"] == report["membership"],
        "Changed membership",
    )
    return roster


def pixels(root, row, split):
    if split in SPLITS:
        return cos_pixels(root, row)
    require(split == PUBLIC, "No such phase")
    file = (root / row["image"]["file"]).resolve()
    require(file.is_relative_to(office(root) / "images"), "Image outside study")
    raw = file.read_bytes()
    require(sha256(raw).hexdigest() == row["digest"], "Independent source changed")
    bgr = cv.imdecode(np.frombuffer(raw, dtype=np.uint8), cv.IMREAD_COLOR)
    require(bgr is not None and max(bgr.shape[:2]) <= 1800, "Unexpected COCO geometry")
    return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def worker():
    require(revision() == SPEC["control"]["worker"], "Different Apollo worker")
    for filename, key in [("thor14-spatial.json", "spatial"), ("thor.json", "parentDigest")]:
        raw = (HERE.parent / "assets" / filename).read_bytes().replace(b"\r\n", b"\n")
        require(sha256(raw).hexdigest() == SPEC["control"][key], "Unverified baseline")
    return SPEC["control"]["worker"]


def counts(rows):
    return dict(
        images=len(rows),
        publishers=len({r["image"]["author"] for r in rows}),
        sources=dict(Counter(r["image"]["source"] for r in rows)),
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    worker()
    print({split: counts(rows) for split, rows in images(args.root).items()})
