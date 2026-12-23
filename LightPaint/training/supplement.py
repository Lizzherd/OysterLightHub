"""Test a small set of additional portraits without replacing the COS evaluation population.

Pass the observation files AFTER the joint image and geometry audit. The base
directory is read-only. The output is a complete candidate release, including
a decision and evidence when the original COS-only model wins.
"""

import argparse
import json
from pathlib import Path

from fit import counts, dedupe, evaluate, fit, partition, sample_weights
from upgrade import average, check_vectors, read_data, verify_holdout


def trial(base, artists, external, portrait, report):
    if portrait["version"] != report["version"] or counts(base) != report["accepted"]:
        raise ValueError("Base release does not match the supplied observations")
    if not artists or not base:
        raise ValueError("Both portrait sources are required")
    all_rows = base + artists + external
    if len(set(r["id"] for r in all_rows)) != len(all_rows) or len(list(dedupe(all_rows))) != len(all_rows):
        raise ValueError("Duplicate image across sets. Audit all images together before running the trial.")
    authors = {}
    for row in all_rows:
        if not row["author"] or authors.setdefault(row["work"], row["author"]) != row["author"]:
            raise ValueError("Every work needs a single author group")
    holdout = verify_holdout(base + artists, external) if external else []

    def faces(data, name):
        return [r for r in data if "light" in r and partition(r["author"]) == name]

    train, validation = faces(base, "train"), faces(base, "validation")
    extra = faces(artists, "train")
    if not extra or len(extra) > 0.10 * len(train):
        raise ValueError("Keep photography supplements below 10% of the COS training count")
    if not validation or counts(train) != report["light"]["splits"]["train"]:
        raise ValueError("Training population changed")
    mix = train + extra
    w = sample_weights(mix)
    fraction = float(w[len(train) :].sum() / w.sum())
    if fraction > 0.10:
        raise ValueError("The auxiliary weight exceeds 10%")
    original = portrait["light"]
    candidate = fit(mix, "light")
    # Fix the denominator, unselected intervals and the evaluation population.
    candidate.update(count=len(train), supplementCount=len(extra), baseline=original["baseline"])
    base_val = evaluate(validation, original, "light", deployed=True)
    if base_val != report["light"]["validation"]:
        raise ValueError("Reproduce the COS-only model first")
    measured = evaluate(validation, candidate, "light")
    candidate["conditional"] = [k for k, r in measured.items() if r["reductionPercent"] >= 3.0]
    mix_val = evaluate(validation, candidate, "light", deployed=True)
    change = {
        k: round(mix_val[k]["reductionPercent"] - r["reductionPercent"], 2) for k, r in base_val.items()
    }
    delta = round(average(mix_val) - average(base_val), 2)
    # The decision is fixed before reading test outcomes.
    adopt = delta >= 0.20 and min(change.values()) >= -1.0
    decision = {
        "version": portrait["version"],
        "acceptedArt": counts(artists),
        "artFaceTraining": counts(extra),
        "cosFaceTraining": counts(train),
        "auxiliaryWeightPercent": round(100 * fraction, 3),
        "selected": "cos+art" if adopt else "cos",
        "requiredGainPP": 0.20,
        "maxRegressionPP": 1.0,
        "baseline": "COS weighted medians",
        "validation": {
            "cos": average(base_val),
            "cosAndArt": average(mix_val),
            "deltaPP": delta,
            "targetDeltaPP": change,
            "candidate": mix_val,
        },
    }
    groups = {"validation": validation, "test": faces(base, "test")}
    if holdout:
        groups["external"] = [r for r in holdout if "light" in r]
    for name, rows in groups.items():
        if counts(rows) != report["light"]["splits"][name]:
            raise ValueError("Evaluation set changed")
        before = evaluate(rows, original, "light", deployed=True)
        after = evaluate(rows, candidate, "light", deployed=True)
        if name != "validation":
            decision[name] = {"cos": average(before), "cosAndArt": average(after)}
        if adopt:
            report["light"][name] = after
            report["light"][name + "MeanReduction"] = average(after)
    if adopt:
        portrait["light"] = candidate
        report["selection"]["light"] = measured
        report["light"]["conditional"] = candidate["conditional"]
    report["supplement"] = {
        k: decision[k] for k in ("selected", "acceptedArt", "artFaceTraining", "auxiliaryWeightPercent")
    }
    return decision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("observations", "extra", "base", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--external", type=Path)
    args = p.parse_args()
    if args.output.resolve() == args.base.resolve():
        p.error("Use a new output directory")

    def get(name):
        return json.loads((args.base / (name + ".json")).read_text("utf8"))

    model, report = get("portrait-model"), get("portrait-validation")
    outcome = trial(
        read_data(args.observations),
        read_data(args.extra),
        read_data(args.external) if args.external else [],
        model,
        report,
    )
    args.output.mkdir(exist_ok=True, parents=True)
    for stem, obj in [
        ("portrait-model", model),
        ("portrait-validation", report),
        ("portrait-vectors", check_vectors(model)),
        ("supplement-validation", outcome),
    ]:
        opts = {"separators": (",", ":")} if obj is model else {"indent": 2}
        (args.output / (stem + ".json")).write_text(
            json.dumps(obj, ensure_ascii=False, allow_nan=False, **opts) + "\n", "utf8"
        )
    print("Selected", outcome["selected"], "validation change", outcome["validation"]["deltaPP"], "pp")
    print(outcome["acceptedArt"], outcome["artFaceTraining"], outcome["test"])


if __name__ == "__main__":
    main()
