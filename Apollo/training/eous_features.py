"""Sparse original-resolution features for Eous. No label masks as input.

Signal consists of the two winning classes, their confidences, local evidence
and image colour. The dense maps are local to one photo and never exported.
"""

import hashlib
from io import BytesIO

from eous_data import SPLIT_DIGESTS, np, read, require, stamp, verified_plan
from eous_views import approved, read_image

# isort: split
# eous_data exposes the project directory before loading shared runtime code.
from eous import TERMS, positions, sparse

__all__ = ["TERMS", "positions", "samples", "sparse", "training"]


def samples(job, part):
    from PIL import Image

    plan = verified_plan(job)
    if part == "audit":
        approved(job)
    records = read(job / "manifest.json")["items"][part]
    require(stamp(records) == SPLIT_DIGESTS[part], "Unexpected image manifest")
    records_cache = read(job / (part + "-cache.json"))
    for index, row in enumerate(records):
        key = row["key"]
        rgb = read_image(job, row)
        mask = (job / "images" / (key + ".png")).read_bytes()
        require(hashlib.sha256(mask).hexdigest() == row["mask"], "Ground truth changed")
        with Image.open(BytesIO(mask)) as png:
            label = np.asarray(png, dtype=np.int16) - 1
        data = (job / "views" / (key + ".npz")).read_bytes()
        require(hashlib.sha256(data).hexdigest() == records_cache["hashes"][key], "Cache changed")
        with np.load(BytesIO(data), allow_pickle=False) as d:
            require(
                str(d["jpeg"]) == row["jpeg"]
                and str(d["plan"]) == stamp(plan)
                and str(d["device"]) == records_cache["device"],
                "Wrong cached model",
            )
            views = {k: d[k] for k in ("a", "b", "p", "q", "f", "l")}
        require(
            all(views[k].shape == label.shape for k in ("a", "b", "p", "q"))
            and all(views[k].shape == (192, 192) for k in ("f", "l")),
            "Mismatched output shape",
        )
        yield index, key, rgb, views, label


def training(job):
    plan = verified_plan(job)
    rows, targets = [], []
    stats = {"images": 0, "pixelCount": 0, "disagreements": 0, "effective": 0}
    generator = np.random.default_rng(plan["seed"])
    for index, key, rgb, views, truth in samples(job, "train"):
        stats["images"] += 1
        loc = positions(views)
        a, b = views["a"], views["b"]
        stats["pixelCount"] += int((truth >= 0).sum())
        stats["disagreements"] += int((truth.flat[loc] >= 0).sum())
        keep = (truth.flat[loc] == a.flat[loc]) | (truth.flat[loc] == b.flat[loc])
        loc = loc[keep]
        stats["effective"] += len(loc)
        n = min(len(loc), plan["learner"]["maxPerImage"])
        if n:
            where = generator.choice(loc, n, replace=False)
            rows.append(sparse(rgb, views, where))
            targets.append((truth.flat[where] == b.flat[where]).astype(np.float32))
        if (index + 1) % 150 == 0:
            print("Features", index + 1, flush=True)
    x, y = np.concatenate(rows), np.concatenate(targets)
    stats.update(sampled=len(y), positive=int(y.sum()), effectiveImages=len(rows))
    return x, y, stats
