"""Replay the frozen Sif 1.3.0 independent follow-up. No fitting or downloads.

Use the original private ledgers under sif-next/check-776. Cross-check each
published aggregate and the paired, author-level, post-hoc bootstrap. Private
per-photo material and individual identifiers are never output.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import sif
from fit import counts
from sif_samples import hash_file, read

RESULTS = {
    "preregistered.json": "a3a960f477d1f5e58a1bf489bb6f14b4abbd8508a4f7d318fa8d316ed7574d60",
    "sif-confirmation.json": "7ca9afd00837a8d00f954fe8660b401aff20056f2cf1d0621d677012f407c6a7",
    "sif-interval.json": "c868709fb3fd8639ad41836534b4b2f8d9878f0c55882c589a0a24ca0ec2b7f6",
    "faces-obs.ndjson": "bc0c48691078cd21cf73c27f44be375c723b9397a8b9fd04832d6a46a7d2cdb6",
}
TIERS = [(260, 28), (230, 20), (215, 18), (200, 18)]


def read_json(path):
    return json.loads(path.read_text("utf-8-sig"))


def tier(record):
    for x, y in TIERS:
        if (
            record["views"] >= x
            and record["likes"] >= y
            and record["likes"] >= 0.08 * record["views"]
        ):
            return f"{x}/{y}"
    raise ValueError("Candidate below fixed tier thresholds")


def intervals(rows, old, new):
    actual = np.asarray([r["light"] for r in rows], dtype=float)
    authors, indices = np.unique([r["author"] for r in rows], return_inverse=True)

    def author_means(values):
        total = np.zeros((len(authors), values.shape[1]), float)
        np.add.at(total, indices, values)
        return total / np.bincount(indices)[:, None]

    first = author_means(abs(actual - old[:, :, 1]))
    second = author_means(abs(actual - new[:, :, 1]))
    covered = author_means((actual >= new[:, :, 0]) & (actual <= new[:, :, 2]))
    random = np.random.default_rng(123218)
    draws = random.integers(0, len(authors), size=(2000, len(authors)))
    gains = 100 * (1 - second[draws].mean(1) / first[draws].mean(1))

    def limits(values):
        return [round(float(v), 4) for v in np.quantile(values, [0.025, 0.975])]

    return {
        "authors": len(authors),
        "photos": len(rows),
        "interval95": limits(gains.mean(1)),
        "coverage95": limits(covered[draws].mean((1, 2)) * 100),
        "metrics": {name: limits(gains[:, i]) for i, name in enumerate(sif.NAMES)},
    }


def replay(folder):
    if any(hash_file(folder / file) != digest for file, digest in RESULTS.items()):
        raise ValueError("Unexpected evaluation version")
    plan, score, bootstrap = [read_json(folder / f) for f in list(RESULTS)[:3]]
    audit = score["audit"]
    files = {
        folder / "search.ndjson": plan["candidates"]["sha256"],
        folder / "global.ndjson": audit["globalSha256"],
        folder / "global-obs.ndjson": audit["observationsSha256"],
        folder / "quality.json": audit["qualitySha256"],
        sif.ASSETS / "sif-model.json": score["model"],
        sif.ASSETS / "portrait-model.json": score["prior"],
    }
    if any(hash_file(file) != digest for file, digest in files.items()):
        raise ValueError("Inputs or weights changed")
    if (
        plan["Sif"] != score["model"]
        or plan["baseline"] != score["prior"]
        or score["productionChange"]
    ):
        raise ValueError("Unplanned model switch")
    registered = read(folder / "search.ndjson")
    eligible = read(folder / "global.ndjson")
    rows = read(folder / "faces-obs.ndjson")
    prior = sif.release()
    before = sif.baseline(rows, prior)
    model = read_json(sif.ASSETS / "sif-model.json")
    after = sif.predict_serialized(model, rows, before)
    if sif.check_vectors(model, rows, before, after) > 1e-6:
        raise ValueError("Python and Node disagree")
    tiers = {r["id"]: tier(r) for r in registered}
    for key, values in score["subsets"].items():

        def include(r, group=key):
            return group == "all" or tiers[r["id"]] == group

        keep = np.array([include(r) for r in rows])
        subset = [r for r in rows if include(r)]
        metric = sif.comparison(subset, prior, before[keep], after[keep]) if subset else None
        actual = {
            "registered": counts([r for r in registered if include(r)]),
            "eligible": counts([r for r in eligible if include(r)]),
            "faces": counts(subset),
            "metrics": metric,
        }
        if actual != values:
            raise ValueError(f"Aggregate mismatch on {key}")
    for k, v in intervals(rows, before, after).items():
        if v != bootstrap[k]:
            raise ValueError(f"Bootstrap mismatch on {k}")
    return {"plan": plan, "evaluation": score, "posthoc": bootstrap}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    args = p.parse_args()
    result = replay(args.private)
    out = args.private / "sif-followup.json"
    out.write_bytes(
        (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")
    )
    print(
        "Checked frozen Sif model", result["evaluation"]["version"], result["posthoc"]["interval95"]
    )
