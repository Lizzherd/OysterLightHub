"""Fit bounded source-luminance interpolators. No reference lights enter training."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from loki_fresh_data import digest, read, require, write
from loki_sampling_collect import LOCK, allowed, backend, config, mode, output, select


def rows(base, phase):
    plan = config(base)
    code = backend()
    items = []
    cameras = 0
    peak = 0
    empty = 0
    for b in mode(base, phase):
        table = allowed(base, b, plan, ["view", "label", "q", "p"])
        selected = select(b, table, plan)
        for key, (j, indices) in selected.items():
            entry = read(output(base, b, key))
            require(
                entry["header"]
                == {"building": b, "scene": key, "view": j, "backend": code, "plan": LOCK},
                "Stale capture",
            )
            peak = max(peak, entry["peakMiB"])
            cameras += 1
            if not entry["rows"]:
                empty += 1
            seen = set()
            for rec in entry["rows"]:
                i = rec["index"]
                require(
                    i in indices and i not in seen and rec["label"] == table["label"][i],
                    "Foreign material row",
                )
                seen.add(i)
                y = rec["levels"][0]["whole"]
                require(y == table["p"][i].tolist(), "Wrong pure observation")
                for pct, condition in zip(plan["percent"], rec["levels"], strict=True):
                    require(
                        condition["eligible"] or condition["whole"] == condition["selected"],
                        "Missing fallback",
                    )
                    items.append(
                        {
                            "building": b,
                            "camera": cameras,
                            "record": i,
                            "level": pct,
                            "label": rec["label"],
                            "scene": table["q"][i, :6].tolist(),
                            "clean": y,
                            **condition,
                        }
                    )
    require(items and peak <= 1000 and len(items) % 3 == 0, "Missing observations")
    data = {k: np.array([r[k] for r in items]) for k in items[0]}
    require(data["signals"].shape == (len(items), len(plan["signals"])), "Changed feature layout")
    require(np.isfinite(data["signals"]).all(), "Unavailable signal")
    info = {
        "sourceFrames": cameras,
        "noEligibleTargetFrames": empty,
        "targets": len(items) // 3,
        "cases": len(items),
        "active": int(data["eligible"].sum()),
        "allocatorPeakMiB": peak,
    }
    return data, info


def balanced(data, idx):
    """Equal building, then camera, then connected component, then mixture."""
    counts = Counter()
    materials = defaultdict(set)
    cameras = defaultdict(set)
    for i in idx:
        b, c, k = data["building"][i], data["camera"][i], data["record"][i]
        counts[b, c, k] += 1
        materials[b, c].add(k)
        cameras[b].add(c)

    def sample(b, c, k):
        return 1.0 / (len(cameras) * len(cameras[b]) * len(materials[b, c]) * counts[b, c, k])

    w = np.asarray([sample(data["building"][i], data["camera"][i], data["record"][i]) for i in idx])
    require(len(w) > 0 and abs(w.sum() - 1) < 1e-8, "Wrong sampling weights")
    return w


def optimal(delta, target, weight):
    """Exact one-dimensional L1 fit with a shared coefficient in [0,1]."""
    active = delta != 0
    if not active.any():
        return 0.0, float(np.sum(weight[:, None] * abs(target)))
    ratios = target[active] / delta[active]
    w = (weight[:, None] * abs(delta))[active]
    order = np.argsort(ratios, kind="stable")
    cum = np.cumsum(w[order])
    pick = order[np.searchsorted(cum, 0.5 * cum[-1])]
    a = round(float(np.clip(ratios[pick], 0, 1)), 8)
    return a, float(np.sum(weight[:, None] * abs(target - a * delta)))


def grow(data):
    idx = np.arange(len(data["level"]))
    w = balanced(data, idx)
    features = data["signals"]
    delta = data["selected"] - data["whole"]
    target = data["clean"] - data["whole"]

    def fit(ids):
        return optimal(delta[ids], target[ids], w[ids])

    def enough(ids):
        return (
            len(ids) >= 90
            and len(set(data["camera"][ids])) >= 30
            and len(set(data["building"][ids])) >= 3
        )

    def node(ids, depth):
        scalar, start = fit(ids)
        if depth == 2 or len(ids) < 180 or start <= 0:
            return scalar
        best = start
        best_split = None
        for j in range(features.shape[1]):
            values = features[ids, j]
            cuts = np.unique(np.round(np.percentile(values, np.arange(10, 100, 10)), 8))
            for cut in cuts:
                left = ids[values <= cut]
                right = ids[values > cut]
                if not enough(left) or not enough(right):
                    continue
                error = fit(left)[1] + fit(right)[1]
                if error < best - 1e-12 and error <= start * 0.99:
                    best = error
                    best_split = j, float(cut), left, right
        if best_split is None:
            return scalar
        j, cut, left, right = best_split
        return [j, cut, node(left, depth + 1), node(right, depth + 1)]

    active = idx[data["eligible"]]
    require(enough(active), "No multi-building support")
    return {"1.20.0": fit(active)[0], "1.21.0": node(active, 0)}


def sample(data, model):
    values = np.empty(len(data["whole"]))

    def visit(ids, node):
        if not isinstance(node, list):
            require(0 <= node <= 1, "Invalid blend coefficient")
            values[ids] = node
            return
        col, cut, a, b = node
        on_left = data["signals"][ids, col] <= cut
        visit(ids[on_left], a)
        visit(ids[~on_left], b)

    visit(np.arange(len(values)), model)
    values[~data["eligible"]] = 0
    q = np.round(data["whole"] + values[:, None] * (data["selected"] - data["whole"]), 1)
    require(
        np.isfinite(q).all() and np.all(np.diff(q, axis=1) >= 0) and np.min(q) >= 0 and np.max(q) <= 255,
        "Invalid percentiles",
    )
    return q


def freeze(base):
    plan = config(base)
    folder = base / "sampling"
    require(not (folder / "review.json").exists(), "Development review already sealed")
    train, stats = rows(base, "fit")
    models = grow(train)
    for m in models.values():
        sample(train, m)
    payload = {
        "protocol": LOCK,
        "backend": backend(),
        "training": stats,
        "signals": plan["signals"],
        "models": models,
    }
    path = folder / "fit.json"
    if path.exists():
        require(read(path) == payload, "Different calibration")
    else:
        write(path, payload)
    lock = folder / "frozen.json"
    entry = {"protocol": LOCK, "fit": digest(path)}
    if lock.exists():
        require(read(lock) == entry, "Different frozen parameters")
    else:
        write(lock, entry)
    print(entry, stats, models)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    freeze(p.parse_args().base)
