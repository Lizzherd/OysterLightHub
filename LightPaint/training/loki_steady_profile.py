"""Fit the two passed repeated-source candidates on training folds only.

The profile stays in the private research directory. Runtime code never
loads it. This command does not access any external or validation dataset.
"""

import argparse
import json
from pathlib import Path

from loki import MODELS, Q, as_trees, np, predict, predict_tree
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_fit import predictions, replay, short, weights
from loki_fresh_samples import dataset
from loki_hybrid import expected_bounds
from loki_mask_fit import correction, design
from loki_mask_measure import measurements
from loki_steady import (
    LOCK,
    SUMMARY,
    config,
    correct,
    previous_config,
    repeat_target,
    scale_config,
)


def ancestry(base):
    previous_config(base)
    sp, plan = scale_config(base), config(base)
    result = read(SUMMARY)
    receipt = read(base / "steady-report.json")
    require(
        result == receipt
        and result["protocol"] == LOCK
        and all(row["passed"] for row in result["screens"].values()),
        "Development study must match and pass before fitting a private profile",
    )
    net = read(base / "candidate.json")
    require(
        net["version"] == "1.7.0"
        and net["blend"] == sp["fixedFraction"]
        and net["baseline"] == digest(MODELS / "loki.json"),
        "Wrong candidate",
    )
    return {
        "study": LOCK,
        "masks": plan["previousLock"],
        "scale": plan["scaleLock"],
        "versions": plan["versions"][3:],
        "tree": digest(MODELS / "loki.json"),
        "network": digest(base / "candidate.json"),
        "development": sha(SUMMARY.read_bytes().replace(b"\r\n", b"\n")),
        "measurements": digest(base / "mask-measurements.npy"),
    }


def train(base):
    from sklearn.ensemble import HistGradientBoostingRegressor

    header = ancestry(base)
    cp, sp = previous_config(base), scale_config(base)
    d = dataset(base)
    prior, _ = predictions(base, d, "prior")
    net, _ = predictions(base, d, "net-1.7.0")
    extra, _ = measurements(base)
    inner = prior[:, 2] + sp["fixedFraction"] * (net[:, 2] - prior[:, 2])
    residual = d["y"][:, 2, None] - inner
    auxiliary = repeat_target(d["scene"], d["label"], d["patch"], d["view"], inner[:, 1])
    w = weights(d)
    models = []
    checks = []
    for j, version in enumerate(header["versions"]):
        x = design(d["x"], prior[:, 2], net[:, 2], extra if j else None, cp)
        trees = []
        errors = []
        for i, q in enumerate([*Q, None]):
            if q is None:
                loss = "squared_error"
                target = auxiliary
            else:
                loss = "absolute_error" if q == 0.5 else "quantile"
                target = residual[:, i]
            reg = HistGradientBoostingRegressor(
                loss=loss, quantile=q if loss == "quantile" else None, **cp["regressor"]
            )
            reg.fit(x, target, sample_weight=w)
            portable = as_trees(reg)
            diff = float(np.max(np.abs(reg.predict(x) - predict_tree(portable, x))))
            require(diff < 1e-5, "Portable correction drift")
            errors.append(round(diff, 12))
            trees.append(portable)
        models.append({"version": version, "features": x.shape[1], "trees": trees})
        checks.append({"version": version, "maxTrainingExportDifference": errors})
        print(version, "fits", len(trees), "max training drift", max(errors), flush=True)
    body = {"format": "OysterLightLab/LokiRepeatedStudy/1", "header": header, "profiles": models}
    return body, checks


def context(base):
    path = base / "steady-private.json"
    lock = read(base / "steady-private-lock.json")
    require(lock["digest"] == digest(path), "Changed private profile")
    body = read(path)
    require(body["header"] == lock["header"] == ancestry(base), "Profile provenance mismatch")
    require(
        body["format"] == "OysterLightLab/LokiRepeatedStudy/1" and len(body["profiles"]) == 2,
        "Wrong profile",
    )
    return {
        "tree": read(MODELS / "loki.json"),
        "network": read(base / "candidate.json"),
        "profiles": body["profiles"],
        "steady": config(base),
        "mask": previous_config(base),
        "digest": lock["digest"],
    }


def estimate(x, extra, ctx):
    n = len(x)
    require(n > 0 and extra.shape == (n, len(ctx["mask"]["maskFeatures"])), "Missing mask input")
    prior = predict({"x": short(x), "old": np.zeros((n, 5, 3)), "use": np.ones(n, bool)}, ctx["tree"])
    net = replay(x, ctx["network"])
    fixed = prior.copy()
    fixed[:, 2] += ctx["network"]["blend"] * (net[:, 2] - prior[:, 2])
    out = [prior, fixed]
    for i, model in enumerate(ctx["profiles"]):
        z = design(x, prior[:, 2], net[:, 2], extra if i else None, ctx["mask"])
        require(
            z.shape[1] == model["features"]
            and len(model["trees"]) == 4
            and model["version"] == ctx["steady"]["versions"][3 + i],
            "Wrong correction parameters",
        )
        residual = np.column_stack([predict_tree(t, z) for t in model["trees"]])
        first, _ = correction(fixed, residual[:, :3], ctx["mask"])
        final, _ = correct(first, residual[:, 3], ctx["steady"])
        out.append(final)
    rest = [0, 1, 3, 4]
    require(
        all(expected_bounds(v) and np.array_equal(v[:, rest], prior[:, rest]) for v in out),
        "Other lighting targets changed",
    )
    return np.stack(out, axis=1)


def run(base):
    body, checks = train(base)
    encoded = (json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    file = base / "steady-private.json"
    receipt = base / "steady-private-lock.json"
    if not file.exists():
        with file.open("xb") as f:
            f.write(encoded)
    require(file.read_bytes() == encoded, "Refusing to alter previous private profile")
    frozen = {"header": body["header"], "bytes": len(encoded), "digest": sha(encoded), "checks": checks}
    if receipt.exists():
        require(read(receipt) == frozen, "Changed private profile receipt")
    else:
        write(receipt, frozen)
    print("Private model", frozen["digest"], len(encoded), "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    run(p.parse_args().base)
