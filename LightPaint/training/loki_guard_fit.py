"""Fit two full-or-none sampling policies by leaving out one training building at a time.

Inputs are original training-source observations only. Reference lamps never
enter this code; the existing 1.2 model is used solely for sensitivity.
"""

import argparse
from pathlib import Path

import numpy as np
from loki import HERE, MODELS
from loki_fresh_data import digest, read, require, sha, write
from loki_sampling_collect import FIT, backend
from loki_sampling_collect import LOCK as PRIOR
from loki_sampling_collect import config as original
from loki_sampling_fit import balanced, grow, rows
from loki_sampling_report import bands

LOCK = "d57bcbae8048e680d645a4064a39f28ad9b9d0eb306978ac5b64e00dca5f585d"
PLAN = HERE / "loki-guard-plan.json"


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed protection study")
    if base is not None:
        dest = base / PLAN.name
        if not dest.exists():
            dest.write_bytes(raw)
        require(sha(dest.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different protocol")
    plan = read(PLAN)
    require(plan["samplingPlan"] == PRIOR and plan["training"] == list(FIT), "Invalid rotation")
    require(plan["features"][:12] == original(base)["signals"], "Changed observable signals")
    return plan


def subset(data, mask):
    return {k: v[mask] for k, v in data.items()}


def folds(d):
    require(set(d["building"]) == set(FIT), "Use only the five registered source buildings")
    for leave in FIT:
        hold = d["building"] == leave
        require(set(d["camera"][hold]).isdisjoint(set(d["camera"][~hold])), "Camera split changed")
        yield leave, hold


def signals(d, whole, part):
    """Only measurements available in the current image."""
    first = d["whole"]
    matched = d["selected"]
    change = matched - first
    span = first[:, 2] - first[:, 0]
    center = whole[:, 1]
    delta = part[:, 1] - center
    return np.column_stack(
        [
            d["signals"],
            first[:, 1],
            np.abs(change[:, 1]) / (10 + span),
            (change[:, 2] - change[:, 0]) / (10 + span),
            center,
            delta,
            np.abs(delta),
        ]
    ).astype(np.float32)


def benefit(d, whole, part, pure):
    before = np.abs(d["whole"] - d["clean"]).mean(axis=1)
    after = np.abs(d["selected"] - d["clean"]).mean(axis=1)
    return 0.5 * (before - after + abs(whole[:, 1] - pure[:, 1]) - abs(part[:, 1] - pure[:, 1]))


def supervision(value, control):
    utility = np.clip(value, -20, 20) * np.where(control, 2.0, 1.0)
    return np.column_stack([utility, value >= 1.5, value <= -1.5, value <= -8.0])


def encode_tree(tree):
    def visit(i):
        if tree.children_left[i] < 0:
            return [round(float(x), 10) for x in tree.value[i, :, 0]]
        return {
            "feature": int(tree.feature[i]),
            "cut": round(float(tree.threshold[i]), 10),
            "left": visit(tree.children_left[i]),
            "right": visit(tree.children_right[i]),
        }

    return visit(0)


def forecast(model, x):
    count = model["output"]
    total = np.zeros((len(x), count))

    def visit(branch, ids):
        if isinstance(branch, list):
            total[ids] += np.asarray(branch, float)
            return
        branch_left = x[ids, branch["feature"]] <= branch["cut"]
        visit(branch["left"], ids[branch_left])
        visit(branch["right"], ids[~branch_left])

    require(len(model["trees"]) == 48 and count in (1, 4), "Unknown policy")
    for tree in model["trees"]:
        visit(tree, np.arange(len(x)))
    return total / len(model["trees"])


def choose(estimate, eligible):
    require(
        estimate.shape in ((len(eligible), 1), (len(eligible), 4)) and np.isfinite(estimate).all(),
        "Invalid estimate",
    )
    take = eligible & (estimate[:, 0] > 0)
    if estimate.shape[1] == 4:
        take &= (estimate[:, 1] - estimate[:, 2] > 0.03) & (estimate[:, 3] < 0.075)
    return take


def decide(d, x, model):
    select = choose(forecast(model, x), d["eligible"])
    return np.where(select[:, None], d["selected"], d["whole"])


def fit_one(d, tree, plan):
    from sklearn.ensemble import ExtraTreesRegressor

    whole, part, pure = (bands(d, d[name], tree) for name in ["whole", "selected", "clean"])
    x = signals(d, whole, part)
    require(x.shape[1] == len(plan["features"]) and np.isfinite(x).all(), "Nonfinite feature")
    training = supervision(benefit(d, whole, part, pure), d["level"] == 0)
    w = balanced(d, np.arange(len(x)))
    valid = d["eligible"]
    out = grow(d)
    parity = 0.0
    for version, k in [("1.22.0", 1), ("1.23.0", 4)]:
        estimator = ExtraTreesRegressor(
            n_estimators=48,
            max_depth=5,
            min_samples_leaf=32,
            max_features=0.65,
            bootstrap=False,
            criterion="squared_error",
            random_state=plan["seed"],
            n_jobs=1,
        )
        y = training[valid, :k]
        estimator.fit(x[valid], y.ravel() if k == 1 else y, sample_weight=w[valid])
        model = {"output": k, "trees": [encode_tree(t.tree_) for t in estimator.estimators_]}
        ours = forecast(model, x)
        reference = estimator.predict(x).reshape(len(x), k)
        err = float(abs(ours - reference).max())
        require(
            err < 1e-6 and np.array_equal(choose(ours, valid), choose(reference, valid)),
            "Export parity failed",
        )
        parity = max(parity, err)
        out[version] = model
    return out, parity


def fit(base):
    import sklearn

    plan = config(base)
    folder = base / "guard"
    folder.mkdir(exist_ok=True)
    require(not (folder / "review.json").exists(), "Study is sealed")
    d, _ = rows(base, "fit")
    tree = read(MODELS / "loki.json")
    result = {"protocol": LOCK, "backend": backend(), "scikitLearn": sklearn.__version__, "folds": {}}
    for leave, hold in folds(d):
        x = subset(d, ~hold)
        fitted, parity = fit_one(x, tree, plan)
        result["folds"][leave] = {
            "rows": len(x["level"]),
            "fitBuildings": sorted(set(x["building"].tolist())),
            "models": fitted,
        }
        print(leave, len(x["level"]), "maximum export deviation", f"{parity:.4g}", flush=True)
    target = folder / "models.json"
    if target.exists():
        require(read(target) == result, "Different sampling models")
    else:
        write(target, result)
    frozen = folder / "frozen.json"
    lock = {"protocol": LOCK, "sha256": digest(target)}
    if frozen.exists():
        require(read(frozen) == lock, "Different parameter lock")
    else:
        write(frozen, lock)
    print(lock, flush=True)


def locked(base):
    config(base)
    folder = base / "guard"
    source = folder / "models.json"
    require(
        read(folder / "frozen.json") == {"protocol": LOCK, "sha256": digest(source)},
        "Changed model receipt",
    )
    bundle = read(source)
    require(
        bundle["protocol"] == LOCK
        and bundle["backend"] == backend()
        and set(bundle["folds"]) == set(FIT),
        "Different backend",
    )
    for key in FIT:
        require(set(bundle["folds"][key]["fitBuildings"]) == set(FIT) - {key}, "Wrong training buildings")
    return bundle


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    fit(p.parse_args().base)
