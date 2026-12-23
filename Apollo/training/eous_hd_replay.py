"""Check the exact approved HD decision against cached and (optionally) live public frames.

The caller supplies the private research root. Only A2D2 development frames from
the frozen ledger are accepted. This command does not install an adapter, save
images or change the worker's enabled resolution range.
"""

import argparse
import os
import time
from pathlib import Path

from eous_hd_data import (
    PLAN_SHA,
    np,
    pixels,
    read,
    require,
    resize,
    stamp,
    verify,
    write,
)
from eous_hd_model import remap, scores
from eous_hd_review import verify as review
from eous_hd_views import cache
from eous_views import model, predict

# isort: split
from eous import valid_pair


def candidate(job):
    summary = read(job / "result.json")
    gate = review(summary)
    lock = read(job / "lock.json")
    weights = read(job / "selected.json")
    require(
        gate["confirmed"]
        and not gate["enabled"]
        and lock == summary["lock"]
        and lock["protocol"] == PLAN_SHA
        and lock["selected"] == stamp(weights),
        "No validated local HD head",
    )
    require(
        lock["name"] == f"{weights['weights']['kind']}-{weights['threshold']:.2f}",
        "Inconsistent selected head",
    )
    return weights


def apply(views, rgb, head):
    shape = rgb.shape[:2]
    require(
        shape in ((1208, 1920), (round(1208 * 1800 / 1920), 1800))
        and rgb.dtype == np.uint8
        and rgb.shape == (*shape, 3),
        "Unsupported geometry",
    )
    require(
        all(valid_pair((views[x], views[y]), shape) for x, y in [("a", "p"), ("b", "q")]), "Bad view"
    )
    require(
        all(
            views[k].shape == (192, 192) and views[k].dtype == np.uint8 and views[k].max() < 150
            for k in ["f", "l"]
        ),
        "Bad support",
    )
    loc, values = scores(rgb, views, {"selected": head["weights"]})
    take = loc[values["selected"] >= head["threshold"]]
    estimate = remap(views, take)
    require(valid_pair(estimate, shape), "Bad output")
    require(
        np.count_nonzero(estimate[0] != views["a"]) == len(take), "Selected pixels not accounted for"
    )
    return estimate


def replay(root, device):
    job = root / "eous-hd"
    head = candidate(job)
    entries = verify(job)["rows"]["development"]
    # One deterministic example per development sequence. No audit labels are read.
    subset = {}
    for row in entries:
        subset.setdefault(row["sequence"], row)
    os.environ["OYSTER_EOUS_ADAPTER"] = "0"
    os.environ["OYSTER_APOLLO_BASELINE"] = "1"
    worker = model(device) if device != "cache" else None
    summary = {}
    for side in (1800, 1920):
        total = person = updates = delta = before = 0
        gap = 0.0
        times = []
        for row in subset.values():
            rgb = resize(pixels(job, row), side)
            prev = cache(job, row, side)
            expected = apply(prev, rgb, head)
            start = time.monotonic()
            views = predict(worker, rgb) if worker else prev
            if worker:
                require(worker.devices() == {"ade2": device.upper()}, "Unexpected provider")
            got = apply(views, rgb, head)
            times.append(time.monotonic() - start)
            total += got[0].size
            person += np.count_nonzero((views["a"] == 12) != (got[0] == 12))
            updates += np.count_nonzero(got[0] != views["a"])
            delta += np.count_nonzero(got[0] != expected[0])
            before += np.count_nonzero(views["a"] != prev["a"])
            gap = max(gap, float(np.max(np.abs(got[1] - expected[1]))))
        require(total and person == 0, "Invalid replay")
        if device == "cache":
            require(delta == 0 and gap == 0, "Non-deterministic replay")
        summary[str(side)] = dict(
            frames=len(times),
            pixels=total,
            changed=int(updates),
            person=int(person),
            baseDisagreements=int(before),
            headDisagreements=int(delta),
            maxScoreGap=gap,
            medianSeconds=round(float(np.median(times)), 3),
        )
        print(side, summary[str(side)], flush=True)
    result = dict(protocol=PLAN_SHA, device=device, head=stamp(head), results=summary, enabled=False)
    write(job / f"replay-{device}.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--device", choices=("cache", "cpu", "cuda"), default="cache")
    a = cli.parse_args()
    replay(a.root, a.device)
