"""Exploratory domain-transfer check, using only two existing development partitions.

The training decisions and independent audit are never altered here. Neither
experiment gets a second look at any held-out image or its annotation. Score a
frozen head on the other dataset's classes to expose possible negative transfer.
"""

import argparse
from pathlib import Path

from eous_hd_data import np, pixels, read, require, resize, stamp, verify, write
from eous_hd_metrics import Frame
from eous_hd_model import MAP, reference, remap, scores
from eous_hd_replay import candidate
from eous_hd_views import cache
from eous_wood_data import authorized, source
from eous_wood_data import pixels as woodland_pixels
from eous_wood_data import reference as woodland_reference
from eous_wood_data import resized as woodland_resize
from eous_wood_fit import MAP as WOOD
from eous_wood_fit import TERMS, apply, eligible, input_matrix, predict, score
from eous_wood_review import verify as review
from eous_wood_views import cache as woodland_cache


def urban_model(rgb, views, head):
    loc, values = scores(rgb, views, {"head": head["weights"]})
    return remap(views, loc[values["head"] >= head["threshold"]])


def woodland_model(rgb, views, head):
    ids = eligible(views)
    p = np.empty(len(ids), np.float32)
    for j in range(0, len(ids), 49152):
        part = slice(j, j + 49152)
        p[part] = predict(head["weights"], input_matrix(rgb, views, ids[part]), terms=TERMS)
    return apply(views, ids[p >= head["threshold"]])


def cross(root):
    job = root / "eous-hd"
    urban = candidate(job)
    wood = job / "wood"
    report = read(wood / "result.json")
    review(report)
    woodland = read(wood / "selected.json")
    require(stamp(woodland) == report["lock"]["weights"], "Incorrect woodland head")
    result = dict(
        urban=stamp(urban),
        woodland=stamp(woodland),
        woodlandEligible=report["lock"]["passed"],
        enabled=False,
        scope="Development only. Diagnostic comparison after selection. The two datasets have different label rules. Each source model retains its own proposed changes without retuning, then the target ontology is used for scoring. No audit images.",
    )
    for target in ("woodland", "urban"):
        records = (authorized(job) if target == "woodland" else verify(job))["rows"]["development"]
        destination = {}
        with source(job) as src:
            for side in (1920, 1800):
                base, local, external = [], [], []
                for row in records:
                    if target == "woodland":
                        rgb = woodland_resize(woodland_pixels(src, row), side)
                        truth = woodland_resize(woodland_reference(src, row), side)
                        views = woodland_cache(job, row, side)
                        mapping = WOOD
                    else:
                        rgb = resize(pixels(job, row), side)
                        truth = reference(job, resize(pixels(job, row, label=True), side, label=True))
                        views = cache(job, row, side)
                        mapping = MAP
                    frame = Frame(truth, views["a"], row["sequence"], mapping=mapping)
                    base.append(frame.evaluate(views["a"], views["p"]))
                    a = frame.evaluate(*urban_model(rgb, views, urban))
                    b = frame.evaluate(*woodland_model(rgb, views, woodland))
                    local.append(a if target == "urban" else b)
                    external.append(b if target == "urban" else a)
                within = score(base, local)
                across = score(base, external)
                saved = read((job if target == "urban" else wood) / "result.json")
                d = saved["development"][saved["lock"]["name"]]["resolutions"][str(side)]["delta"]
                require(all(np.allclose(d[k], within["delta"][k]) for k in d), "Source replay changed")
                destination[str(side)] = dict(
                    images=len(records),
                    groups=across["groups"],
                    within=within["delta"],
                    transfer=across["delta"],
                    counts=across["counts"],
                )
                print(
                    target,
                    side,
                    len(records),
                    "mIoU,F1 (within,transfer)",
                    [
                        (round(x["delta"]["meanIoU"], 6), round(x["delta"]["f1"], 6))
                        for x in (within, across)
                    ],
                    flush=True,
                )
        result[target + "Development"] = destination
    write(job / "development-transfer.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cross(cli.parse_args().root)
