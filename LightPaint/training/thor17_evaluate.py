"""Group-balanced evaluation and sealed decisions. Use fractional changes."""

from thor17_data import SPEC, np, require
from thor17_model import NAMES

EVAL = SPEC["evaluation"]
PRIOR = SPEC["training"]["controls"]
ORDER = SPEC["training"]["candidates"]


def change(after, before):
    a, b = np.asarray(after, dtype=float), np.asarray(before, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "Invalid error arrays")
    return (b - a) / np.maximum(b, 1e-8)


def by_group(values, groups):
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    result = np.zeros((len(counts), values.shape[1]), dtype=float)
    np.add.at(result, index, values)
    return result / counts[:, None]


def measure(block, bands):
    require(
        bands.shape == (len(block.groups), 5, 3)
        and np.isfinite(bands).all()
        and (np.diff(bands, axis=2) >= 0).all(),
        "Invalid prediction bands",
    )
    diff = block.y[:, :, None] - bands
    levels = np.array(EVAL["levels"])
    quantile = np.maximum(levels * diff, (levels - 1) * diff).mean(2)
    hits = ((diff[:, :, 0] >= 0) & (diff[:, :, 2] <= 0)).astype(float)
    error = by_group(abs(diff[:, :, 1]), block.groups)
    return error, dict(
        mae=error.mean(0).tolist(),
        pinball=by_group(quantile, block.groups).mean(0).tolist(),
        bandCoverage=by_group(hits, block.groups).mean(0).tolist(),
    )


def paired(first, second):
    require(first.shape == second.shape and first.ndim == 2, "Different paired samples")
    n = len(first)
    rng = np.random.default_rng(EVAL["seed"])
    weights = rng.multinomial(n, [1.0 / n] * n, EVAL["bootstrap"]) / n
    gains = change(weights @ second, weights @ first)
    return dict(
        paired95=np.quantile(gains.mean(1), [0.025, 0.975]).tolist(),
        luma95=np.quantile(gains[:, 0], [0.025, 0.975]).tolist(),
    )


def differences(new, baseline):
    gains = change(new["mae"], baseline["mae"])
    return dict(
        targetGain=gains.tolist(),
        meanGain=float(gains.mean()),
        pinballGain=float(change(new["pinball"], baseline["pinball"]).mean()),
    )


def criteria(support, results, split):
    cfg = EVAL[split]
    ok = dict(
        groups=support["groups"] >= cfg["minGroups"],
        activeGroups=support["activeGroups"] >= cfg["minActiveGroups"],
        coverage=support["coverage"] >= cfg["minCoverage"],
    )
    for name in PRIOR:
        row = results[name]
        gate = EVAL["primary" if name == "previous" else "secondary"]
        ok[name + "Mean"] = row["meanGain"] >= gate["minMeanGain"]
        ok[name + "Luma"] = row["targetGain"][0] >= gate["minLumaGain"]
        ok[name + "Individual"] = min(row["targetGain"]) >= -gate["maxRegression"]
        ok[name + "Pinball"] = row["pinballGain"] >= -gate["maxPinballIncrease"]
        if name == "previous":
            ok["positiveLower"] = row["paired95"][0] > 0.0
    return ok


def score(block, bands, split):
    require(split in ("dev", "audit"), "Development or independent phase required")
    baseline = block.features.controls()
    inactive = ~block.features.active
    require(np.array_equal(baseline["previous"][inactive], bands[inactive]), "Fallback changed")
    values, summary = measure(block, bands)
    controls = {}
    for key in PRIOR:
        source = baseline[key]
        require(np.array_equal(source[inactive], bands[inactive]), "Inactive controls disagree")
        errors, before = measure(block, source)
        record = dict(reference=before, **differences(summary, before))
        if key == "previous":
            record.update(paired(errors, values))
            gains = np.abs(source[:, 0, 1] - block.y[:, 0]) - np.abs(bands[:, 0, 1] - block.y[:, 0])
            record["lumaCases"] = dict(
                better=int((gains > 1e-7).sum()),
                worse=int((gains < -1e-7).sum()),
                tied=int((np.abs(gains) <= 1e-7).sum()),
            )
        controls[key] = record
    checks = criteria(block.support, controls, split)
    return dict(summary=summary, controls=controls, checks=checks, passed=all(checks.values()))


def decide(results):
    require(list(results) == ORDER, "Wrong development sweep")
    votes = {
        name: row["controls"]["previous"]["meanGain"] for name, row in results.items() if row["passed"]
    }
    if not votes:
        return None
    best = max(votes.values())
    return next(name for name in ORDER if name in votes and votes[name] >= best - 0.005)


def check_vector(x):
    require(
        isinstance(x, list) and len(x) == len(NAMES) and np.isfinite(x).all() and min(x) >= 0,
        "Bad metric values",
    )


def verify_score(support, record, split):
    stats = record["summary"]
    require(list(record["controls"]) == PRIOR, "Omitted control")
    for summary in (stats, *(r["reference"] for r in record["controls"].values())):
        for key in ("mae", "pinball", "bandCoverage"):
            check_vector(summary[key])
        require(max(summary["bandCoverage"]) <= 1, "Impossible band coverage")
    for name, row in record["controls"].items():
        expected = differences(stats, row["reference"])
        require(all(expected[k] == row[k] for k in expected), "Wrong control gains")
        if name == "previous":
            for k in ("paired95", "luma95"):
                require(
                    len(row[k]) == 2 and np.isfinite(row[k]).all() and row[k][0] <= row[k][1] <= 1,
                    "Bad interval",
                )
            effect = row["lumaCases"]
            require(
                sum(effect.values()) == support["images"]
                and min(effect.values()) >= 0
                and effect["tied"] >= support["images"] - support["active"],
                "Unexplained changes",
            )
    gates = criteria(support, record["controls"], split)
    require(
        record["checks"] == gates and record["passed"] == all(gates.values()), "Eligibility mismatch"
    )
