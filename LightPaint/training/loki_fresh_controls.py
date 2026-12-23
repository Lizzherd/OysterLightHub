"""Retrospective ablation on the training buildings, never a selection step.

Run the production tree recipe on connected regions. No outside measurements
or deployment assets are read for model selection. No fitted trees are shipped.
"""

import argparse
from pathlib import Path

from loki import TARGETS, TREE, gain, make_model, metrics, predict, rnd, tree_model
from loki_fresh_data import digest, read, require, write
from loki_fresh_fit import folds, predictions, short, store_fold
from loki_fresh_samples import LOCK, dataset, np


def train(base, d, context):
    token = read(base / "components.json")["samples"]
    code = "components-context" if context else "components-only"
    for b, data, val, index in folds(d):
        file = base / f"{code}-{b}.npz"
        if file.exists():
            continue
        x = data["x"] if context else short(data["x"])
        hold = val["x"] if context else short(val["x"])
        fit = {"x": x, "y": data["y"], "building": data["building"], "use": np.ones(len(x), bool)}
        check = {"x": hold, "old": np.zeros((len(hold), 5, 3)), "use": np.ones(len(hold), bool)}
        params, error = tree_model(fit, hold)
        estimate = predict(check, make_model(TREE, params))
        write(
            file.with_suffix(".json"),
            {"trainRows": len(x), "checkRows": len(hold), "columns": x.shape[1], "drift": error},
        )
        store_fold(file, index, token, estimate)
        print(code, "held out", b, "rows", len(hold), "width", x.shape[1], flush=True)
    return predictions(base, d, code)


def compare(data, models):
    def rec(first, second):
        a, b = [metrics(data, models[k]) for k in (first, second)]
        diff = gain(b["mae"], a["mae"])
        return {
            "reference": first,
            "candidate": second,
            "meanGainPct": rnd(diff.mean()),
            "maeGainPct": np.round(diff, 6).tolist(),
            "candidateMAE": np.round(b["mae"], 6).tolist(),
            "pinballGainPct": np.round(gain(b["pinball"], a["pinball"]), 6).tolist(),
            "byBuildingMeanGainPct": {
                str(k): rnd(gain(v[0], a["each"][k][0]).mean()) for k, v in b["each"].items()
            },
        }

    return [
        rec("pooled38", "separate38"),
        rec("separate38", "separate88"),
        rec("separate88", "neural88"),
        rec("separate38", "selected"),
        rec("separate88", "selected"),
        rec("pooled38", "selected"),
    ]


def summarize(base, fit_missing=False):
    """Rebuild the diagnostic from sealed fold predictions during report export."""
    decision = read(base / "selection.json")
    picked = decision["chosen"]
    require(
        picked["version"] == "1.7.0" and picked["blend"] == 0.65 and decision["protocol"] == LOCK,
        "Incompatible selection",
    )
    require(
        read(base / "final.json")["selection"] == digest(base / "selection.json"), "Changed selection"
    )
    d = dataset(base)
    prior, _ = predictions(base, d, "prior")
    net, _ = predictions(base, d, "net-1.7.0")
    if fit_missing:
        geom, meta = train(base, d, False)
        context, extra = train(base, d, True)
    else:
        geom, meta = predictions(base, d, "components-only")
        context, extra = predictions(base, d, "components-context")
    for width, stats in ((38, meta), (88, extra)):
        for building, entry in stats.items():
            checks = int(np.sum(d["building"] == building))
            require(
                entry["columns"] == width
                and entry["checkRows"] == checks
                and entry["trainRows"] == len(d["x"]) - checks,
                "Incompatible control folds",
            )
    controls = {
        "pooled38": prior,
        "separate38": geom,
        "separate88": context,
        "neural88": net,
        "selected": prior + 0.65 * (net - prior),
    }
    result = {
        "kind": "Post-selection ablation. Development data only. No additional deployment candidates.",
        "version": "1.7.0-ablation.1",
        "referenceAlgorithm": TREE,
        "protocol": LOCK,
        "decisionSHA256": digest(base / "selection.json"),
        "targets": TARGETS,
        "setup": {
            "pooled38": "Original pooled samples and tree weights per building, 38 predictors",
            "separate38": "Connected regions with the same 38 predictors, tree learner, and building weighting",
            "separate88": "Connected regions with all 88 predictors and the same tree learner and building weighting",
            "neural88": "1.7.0 neural estimator only, including new region multiplicity weights and loss",
            "selected": "1.7.0 blend of 65 percent neural and 35 percent pooled trees",
        },
        "maximumExportDrift": max(j["drift"] for group in [meta, extra] for j in group.values()),
        "comparisons": compare(d, controls),
    }
    return result


def ablate(base):
    output = base / "controls.json"
    require(not output.exists(), "Diagnostic already complete")
    result = summarize(base, fit_missing=True)
    write(output, result)
    for row in result["comparisons"]:
        print(row["reference"], row["candidate"], row["meanGainPct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    ablate(p.parse_args().base)
