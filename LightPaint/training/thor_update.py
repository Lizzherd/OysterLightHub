"""Version 1.3.1 protocol. Locked refit on extra training groups, then new-author audit.

The test stage can only open a model chosen by a validation-only lock. The
selection check never opens observations or targets from the new blind batch.
"""

import argparse
from pathlib import Path

import cv2 as cv
from thor import (
    Dataset,
    adapt,
    crossfit,
    evaluate,
    fit_centers,
    load_data,
    old,
    passes,
    print_scores,
    report,
    snapshot,
    training_reference,
)
from thor_grid import collect

TRAIN = "odin13-train"
BLIND = "odin13-blind"
VERSION = "1.3.1"
RULE = {
    "source": "1.3.0",
    "sameTrainingRecipe": True,
    "validationPreserveMAE": True,
    "validationPreserveQuantileLoss": True,
    "validationPreserveWatchMAE": True,
    "requireOriginalGates": True,
}


def audit_extra(root, blind=False):
    keys, authors, works, hashes = set(), {}, {}, []
    for name in [old.MAIN, old.ART, old.EXTERNAL, TRAIN] + ([BLIND] if blind else []):
        for r in old.records(root / (name + "-obs.ndjson")):
            key = "blind" if name == BLIND else old.split(name, r["author"])
            if name == TRAIN and key != "train":
                raise ValueError("Extra photograph not in a training group")
            if (
                not all(r.get(k) for k in ("id", "author", "work"))
                or r["id"] in keys
                or authors.setdefault(r["author"], key) != key
                or works.setdefault(r["work"], r["author"]) != r["author"]
            ):
                raise ValueError("Cross-partition overlap")
            keys.add(r["id"])
            hashes.append({k: r[k] for k in ("hash", "mirror", "bytesHash")})
    if len(list(old.dedupe(hashes))) != len(keys):
        raise ValueError("Byte duplicate, 64-bit difference hash or mirror match")
    return dict(
        images=len(keys),
        accounts=len(authors),
        works=len(works),
        hammingThreshold=4,
        collisions=0,
        overlappingGroups=0,
        overlappingWorks=0,
    )


def extra(root, name):
    cache = root / "thor-next"
    collect(root, name, cache, 2)
    obs = old.records(root / (name + "-obs.ndjson"))
    events = old.records(root / (name + "-surfaces.ndjson"))
    contexts = old.records(cache / (name + "-context.ndjson"))
    rows = []
    total = usable = 0
    groups = set()
    for a, b, c in zip(obs, events, contexts, strict=True):
        if (
            a["scene"] != c["scene"]
            or c["id"] != a["id"]
            or any(a[k] != b[k] for k in ("author", "id", "source"))
        ):
            raise ValueError("Alignment error")
        total += 1
        groups.add(a["author"])
        usable += bool(b["background"])
        for label, values in b["background"].items():
            if len(values) != 5:
                raise ValueError("Expected five portrait lighting statistics")
            rows.append((a["author"], label, values, a["scene"], c["context"]))
    return rows, dict(images=total, accounts=len(groups), usableImages=usable, **old.count(rows))


def lock(root, source, destination):
    if destination.exists():
        raise ValueError("Provide an unused output directory")
    model, original, static, conditional = snapshot(source)
    if model["version"] != RULE["source"] or old.audit(root) != original["audit"]:
        raise ValueError("Frozen source version has changed")
    summary = {
        k: v for k, v in original.items() if k not in ("test", "external", "openImages", "artHoldout")
    }
    summary["stage"] = "frozen"
    summary["expandedAudit"] = audit_extra(root)
    train_extra, extra_counts = extra(root, TRAIN)
    classes, fallback = training_reference(root, static, conditional)
    data = load_data(root, ["train", "validation"])
    merged = data["train"] + train_extra
    old.disjoint(merged, data["validation"])
    train = Dataset(merged, classes, fallback)
    validation = Dataset(data["validation"], classes, fallback)
    # No changed hyperparameters or target definitions. Refit the selected recipe only.
    a, b, folds = crossfit(train)
    mean, std, terms = fit_centers(train, train.supported)
    params, width, alpha = adapt(train, mean, std, terms, (a, b), True, True)
    candidate = {
        **model,
        "version": VERSION,
        "center": mean.tolist(),
        "scale": std.tolist(),
        "classes": params,
        "width": width,
    }
    source_metrics = original["candidates"][RULE["source"]]["validation"]
    scores = report(validation, conditional, candidate, full=True)
    print_scores(VERSION, scores)
    checks = {
        "originalValidationGate": passes(scores),
        "mae": scores["meanMAEGainPct"] >= source_metrics["meanMAEGainPct"],
        "quantile": scores["meanQuantileLossGainPct"] >= source_metrics["meanQuantileLossGainPct"],
        "watch": scores["watch"]["meanMAEGainPct"] >= source_metrics["watch"]["meanMAEGainPct"],
    }
    promote = all(checks.values())
    summary["expanded"] = {
        "rule": RULE,
        "checks": checks,
        "extra": extra_counts,
        "combined": old.count(merged),
        "folds": folds,
        "promoted": promote,
    }
    summary["candidates"][VERSION] = dict(
        validation=scores, accepted=promote, digest=old.sha(candidate), adaptive=True, blend=True
    )
    selected = candidate if promote else model
    summary.update(version=selected["version"], modelDigest=old.sha(selected))
    summary["selectedTrain"] = summary["expanded"]["combined"] if promote else summary["train"]
    old.write(destination / ("model-" + VERSION + ".json"), candidate, compact=True)
    old.write(destination / ("shrinkage-" + VERSION + ".json"), alpha)
    old.write(destination / "thor.json", selected, compact=True)
    old.write(destination / "thor-validation.json", summary)
    print("Frozen", summary["version"], checks, extra_counts)


def test(root, destination):
    model, summary, static, conditional = snapshot(destination)
    if summary["stage"] != "frozen" or "expanded" not in summary:
        raise ValueError("Holdout must follow the expanded lock")
    evaluate(root, destination)
    summary = old.load(destination / "thor-validation.json")
    classes, fallback = training_reference(root, static, conditional)
    summary["blindAudit"] = audit_extra(root, True)
    blind, counts = extra(root, BLIND)
    scores = report(Dataset(blind, classes, fallback), conditional, model, full=True)
    print_scores("New author audit", scores)
    summary["blind"] = dict(source="independent COS accounts", counts=counts, metrics=scores)
    old.write(destination / "thor-validation.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["lock", "test"])
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    if args.action == "lock":
        if not args.source:
            parser.error("The expanded training run requires --source")
        lock(args.root, args.source, args.output)
    else:
        test(args.root, args.output)
