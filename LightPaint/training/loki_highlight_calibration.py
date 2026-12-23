"""Loki 1.11.0 training-camera support for the frozen per-surface correction.

This follow-up reuses the stored pair predictions without training any new
neural nets. It needs no access to the industrial response measurements.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from loki import HERE, LABELS, np, rnd
from loki_fresh_data import digest, read, require, sha, write
from loki_highlight_mix import evaluate as nested
from loki_highlight_mix import summarize
from loki_highlight_pairs import LOCK as PAIR_LOCK

LOCK = "cf935d5d17bc372afc2b74337fc43677dc03fe45cc2ac03eae6b35a407e2f3ab"
PLAN = HERE / "loki-calibration-plan.json"


def config(base):
    data = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(data) == LOCK, "Changed calibration plan")
    log = base / PLAN.name
    if not log.exists():
        log.write_bytes(data)
    require(sha(log.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Wrong calibration study")
    plan = read(log)
    require(plan["baseProtocol"] == PAIR_LOCK, "Changed nested backbone")
    return plan


def effective(cameras):
    """Equal weight for each nonempty building, then equal weight per camera."""
    n = [v for v in cameras if v > 0]
    return len(n) ** 2 / sum(1 / t for t in n) if n else 0.0


def camera_table(labels, scenes, buildings, plan):
    by_class = defaultdict(set)
    home = {}
    for label, scene, b in zip(labels, scenes, buildings, strict=True):
        if scene in home:
            require(home[scene] == b, "Camera repeated in different buildings")
        else:
            home[scene] = b
        by_class[label].add(scene)
    require(set(by_class) <= set(LABELS), "Unexpected training category")
    result = {}
    for key in LABELS:
        counts = Counter(home[s] for s in by_class[key])
        n = effective(sorted(counts.values()))
        support = min(1.0, (n / plan["fullSupport"]) ** 0.5)
        result[key] = {
            "cameras": sum(counts.values()),
            "buildings": len(counts),
            "effectiveCameras": rnd(n),
            "support": support,
        }
    return result


def adjust_fraction(raw, labels, table, center):
    require(
        np.asarray(raw).shape == (len(labels),) and np.all((raw >= 0) & (raw <= 1)),
        "Invalid mixing fractions",
    )
    factor = np.asarray([table.get(k, {}).get("support", 0.0) for k in labels])
    require(np.all((factor >= 0) & (factor <= 1)), "Invalid support weights")
    # Preserve exact endpoint behavior for both unchanged and unknown inputs.
    result = np.where(factor == 1.0, raw, center + factor * (raw - center))
    require(
        np.isfinite(result).all() and np.all((result >= 0) & (result <= 1)), "Invalid corrected fractions"
    )
    return result


def profile_weight(raw, x, model):
    require(model["protocol"] == LOCK, "Wrong calibration")
    evidence = x[:, -len(LABELS) :]
    require(
        np.isin(evidence, [0, 1]).all() and (evidence.sum(axis=1) == 1).all(), "Expected one material"
    )
    return adjust_fraction(
        raw, np.array(LABELS)[np.argmax(evidence, axis=1)], model["materials"], model["fixed"]
    )


def evaluate(base, matched=None):
    plan = config(base)
    profile, reference, rows = nested(base, return_diagnostics=True) if matched is None else matched
    d, old, net, constants, raw, setup = rows
    source = base / "mix.json"
    receipt = read(base / "mix-report.json")
    require(
        profile == read(source)
        and receipt == {**reference, "profile": digest(source), "profileBytes": source.stat().st_size},
        "The 1.10.0 paired predictions or fit differ from the frozen run",
    )
    require(
        reference["version"] == plan["baseVersion"]
        and setup["constantReference"] == plan["fixedFraction"],
        "Incompatible versions",
    )
    fields = ("label", "scene", "building")
    fraction = np.full(len(raw), np.nan)
    matched_control = np.full(len(raw), np.nan)
    fold_coverage = {}
    for b in sorted(set(d["building"])):
        use = d["building"] == b
        keys = [d[k][~use] for k in fields]
        require(
            len(set(keys[2])) == 7 and not set(keys[1]).intersection(d["scene"][use]),
            "Calibration data leakage",
        )
        table = camera_table(*keys, plan)
        labels = d["label"][use]
        for target, original in [(fraction, raw), (matched_control, constants)]:
            target[use] = adjust_fraction(original[use], labels, table, plan["fixedFraction"])
        fold_coverage[str(b)] = {
            "adjustedMaterials": sum(v["support"] < 1 for v in table.values()),
            "changedRows": int((fraction[use] != raw[use]).sum()),
        }
    all_data = summarize(d, old, net, constants, fraction, setup)
    all_data["versions"][-1] = plan["version"]
    comparison = summarize(d, old, net, matched_control, fraction, setup)
    score = comparison["all"]["maeGainVsControlPct"]
    all_data["matchedControl"] = {
        "reference": "Inner constant with the same camera-count correction",
        "mae": comparison["all"]["mae"][2],
        "maeGainVsMatchedPct": score,
    }
    all_data["gates"]["supportMatchedControl"] = score > 0
    all_data["passed"] = all(all_data["gates"].values())
    table = camera_table(*(d[k] for k in fields), plan)
    estimator = {
        "protocol": LOCK,
        "version": plan["version"],
        "mixer": digest(source),
        "network": reference["network"],
        "fixed": plan["fixedFraction"],
        "materials": table,
    }
    report = {
        "version": plan["version"],
        "protocol": LOCK,
        "network": reference["network"],
        "mixer": digest(source),
        "sourceStudy": digest(base / "mix-report.json"),
        "scope": "Post-selection on the original training buildings. Not independent validation. The 28 paired models were not refit.",
        "changedRows": int((raw != fraction).sum()),
        "byOuterFold": fold_coverage,
        "fullTrainingSupport": {k: {**v, "support": rnd(v["support"])} for k, v in table.items()},
        **all_data,
    }
    return estimator, report


def run(base):
    output = base / "calibration-report.json"
    target = base / "calibration.json"
    require(not output.exists(), "Calibration already sealed")
    profile, report = evaluate(base)
    if not target.exists():
        write(target, profile)
    require(read(target) == profile, "Changed calibration profile")
    report.update({"profile": digest(target), "profileBytes": target.stat().st_size})
    write(output, report)
    print(report["all"], report["matchedControl"], report["gates"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    run(p.parse_args().base)
