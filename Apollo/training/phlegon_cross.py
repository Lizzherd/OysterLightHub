"""Pre-registered two-source Phlegon region reliability experiment.

OpenSurfaces has one vote per author, MIT has one vote per scene.
Use separate commands for fit and audit. The audit reads the other buildings
only after a development winner, inputs and weights have been frozen.
"""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from . import phlegon_fit_regions as fit
else:
    import phlegon_fit_regions as fit

PLAN = Path(__file__).with_name("phlegon_cross_plan.json")
EDGE = 1500


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def stamp(items):
    text = json.dumps(
        items, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    return sha256(text.encode()).hexdigest()


def verify_split(plan):
    required = ("train", "dev", "audit")
    buildings = plan["buildings"]
    names = [b for k in required for b in buildings[k]]
    if (
        set(buildings) != set(required)
        or len(set(names)) != 8
        or [len(buildings[k]) for k in required] != [5, 1, 2]
    ):
        raise ValueError("Overlapping or incomplete split")
    return buildings


def separate(*batches):
    for group in ("author", "photo"):
        known = set()
        for rows in batches:
            items = {r[group] for r in rows}
            if not items or items.intersection(known):
                raise ValueError("Missing or shared " + group)
            known.update(items)


def mixture(left, right):
    separate(left, right)
    return np.concatenate([fit.weights(left) * 0.5, fit.weights(right) * 0.5])


def scores(rows, model):
    return np.fromiter(
        (fit.score(r, model) for r in rows), dtype=np.float64, count=len(rows)
    )


def baselines(rows, pool, frozen):
    raw = np.array([r["confidence"] for r in rows])
    shared, fixed = scores(rows, pool), scores(rows, frozen)
    groups = {}
    for k, n in fit.key_authors(rows).items():
        ids = [i for i, r in enumerate(rows) if r["key"] == k]
        sub = [rows[i] for i in ids]
        groups[k] = (n, ids, sub, fit.metrics(sub, raw[ids])["brier"])
    record = {
        "n": fit.basic(rows),
        "raw": fit.metrics(rows, raw),
        "pooled": fit.metrics(rows, shared),
        "fixed": fit.metrics(rows, fixed),
    }
    return rows, raw, shared, groups, record


def check(source, model, limits, *, intervals=False, predict=scores):
    rows, raw, pool, groups, ref = source
    pred = predict(rows, model)
    result = fit.metrics(rows, pred)
    old = ref["raw"]
    if old["brier"] <= 0 or ref["pooled"]["brier"] <= 0 or old["trusted"]["mass"] <= 0:
        raise ValueError("Invalid baseline")
    gain = 100 * (1 - result["brier"] / old["brier"])
    gain_pool = 100 * (1 - result["brier"] / ref["pooled"]["brier"])
    retention = result["trusted"]["mass"] / old["trusted"]["mass"]
    precision = result["trusted"]["precision"]
    checks = {
        "groups": ref["n"]["authors"] >= limits["minGroups"],
        "raw": gain >= limits["minGainRaw"],
        "pooled": gain_pool >= limits["minGainPooled"],
        "coverage": retention >= limits["minTrustedRetention"],
        "trusted": precision is not None
        and precision
        >= old["trusted"]["precision"] - limits["maxTrustedPrecisionLoss"],
        "ece": result["ece"] <= old["ece"] + limits["maxECEIncrease"],
    }
    materials = {}
    for k, (n, ids, sub, before) in groups.items():
        now = fit.metrics(sub, pred[ids])["brier"]
        if n >= limits["minCommon"]:
            checks["material/" + k] = now <= before + limits["maxBrierRiseCommon"]
        materials[k] = {"groups": n, "claims": len(ids), "raw": before, "proposed": now}
    rec = {
        "proposed": result,
        "retained": retention,
        "gainVsRaw": gain,
        "gainVsPooled": gain_pool,
        "failed": [k for k, passed in checks.items() if not passed],
        "passed": all(checks.values()),
    }
    if intervals:
        rec.update(**ref, **fit.paired(rows, raw, pool, pred), materials=materials)
    return rec


def rank(parts):
    if not parts or not all(d["passed"] for d in parts):
        return None
    worst = max(1.0 - d["gainVsPooled"] / 100.0 for d in parts)
    return worst + 0.2 * sum(d["proposed"]["ece"] for d in parts) / len(parts)


def balanced_test(sources, model, n=2500):
    """Resample scenes within each building jointly for all three models."""
    rng = np.random.default_rng(4319)
    values, bootstrap = [], []
    for rows, raw, pool, _, _ in sources:
        ids = np.unique([r["author"] for r in rows], return_inverse=True)[1]
        count = int(ids.max()) + 1
        y = np.asarray([r["truth"] for r in rows])
        w = fit.weights(rows) * count
        data = np.stack(
            [
                np.bincount(ids, weights=w * (p * p + y * (1 - 2 * p)))
                for p in (raw, pool, scores(rows, model))
            ]
        )
        values.append(data.mean(1))
        draw = rng.integers(0, count, size=(n, count))
        bootstrap.append(data[:, draw].mean(2))
    avg = np.mean(values, axis=0)
    sample = np.mean(bootstrap, axis=0)
    if np.any(sample[:2] <= 0):
        raise ValueError("Unsupported relative gain")
    result = dict(zip(("raw", "pooled", "proposed"), avg.tolist(), strict=True))
    for i, name in enumerate(("gainVsRaw", "gainVsPooled")):
        result[name] = float(100 * (1 - avg[2] / avg[i]))
        result[name + "CI95"] = np.quantile(
            100 * (1 - sample[2] / sample[i]), [0.025, 0.975]
        ).tolist()
    return result


def load_development(root, archives, data, frozen):
    # No audit outcomes (including the earlier original audit) influence ranking.
    from phlegon_transfer_report import retrieve

    plan = read(PLAN)
    split = verify_split(plan)
    v2 = read(frozen / "chosen.json")
    keys = set(v2["keys"])
    parts, counts = fit.read(root, ["train", "dev"])
    supported = {
        k
        for k, num in fit.key_authors(parts["train"]).items()
        if num >= fit.RULE["minTrainingAuthorsForKey"]
    }
    if not keys or supported != keys or not v2["version"].startswith("2.0.0-rc."):
        raise ValueError("Unexpected 2.0 keys or model")
    datasets = {}
    for k in ("train", "dev"):
        os = [r for r in parts[k] if r["key"] in keys]
        mit, frames = retrieve(archives, data, EDGE, keys, extra=split[k])
        counts.update(frames)
        datasets[k] = {"OpenSurfaces": os, "MIT": mit}
    separate(*(rows for part in datasets.values() for rows in part.values()))
    report = {
        "version": plan["version"],
        "policySha": fit.digest(PLAN),
        "fixedSha": fit.digest(frozen / "chosen.json"),
        "manifestSha": fit.digest(root / "sources.ndjson"),
        "populationSha": stamp(datasets),
        "frames": counts,
        "materials": sorted(keys),
        "edge": EDGE,
        "unit": {"OpenSurfaces": "photographer", "MIT": "scene"},
    }
    return plan, v2, datasets, report


def train(root, archives, data, frozen, out, device):
    import torch

    if out.exists() and any(out.iterdir()):
        raise ValueError("Do not overwrite a locked trial")
    torch.set_num_threads(2)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device. Use --device cpu for a separate run.")
        torch.cuda.set_per_process_memory_fraction(0.07)
    plan, v2, sets, report = load_development(root, archives, data, frozen)
    left, right = sets["train"].values()
    mass = mixture(left, right)
    ver = plan["version"]

    def build(mode, ridge, name):
        return fit.fit(left + right, mode, ridge, device, ver + "-" + name, mass=mass)

    pool = build("pooled", 1.0, "pooled")
    dev = {k: baselines(rows, pool, v2) for k, rows in sets["dev"].items()}
    report.update(
        backend=device,
        torch=str(torch.__version__),
        candidates=[],
        training={k: fit.basic(rows) for k, rows in sets["train"].items()},
        references={k: src[-1] for k, src in dev.items()},
    )
    ranked = []
    opt = plan["options"]
    for mode, ridge in product(opt["modes"], opt["ridge"]):
        base = build(mode, ridge, "dev")
        for cap in opt["changeBound"]:
            idx = len(report["candidates"]) + 1
            tag = ver + "-rc." + str(idx)
            model = dict(base, maxChange=cap, version=tag)
            metrics = {k: check(src, model, plan["gates"]) for k, src in dev.items()}
            score = rank(list(metrics.values()))
            report["candidates"].append(
                {
                    "version": tag,
                    "mode": mode,
                    "ridge": ridge,
                    "maxChange": cap,
                    "parameters": len(model["weights"]),
                    "dev": metrics,
                    "rank": score,
                }
            )
            if score is not None:
                ranked.append((score, idx, model))
            print(
                tag,
                [
                    (k, round(v["gainVsRaw"], 2), v["failed"])
                    for k, v in metrics.items()
                ],
                flush=True,
            )
    if device == "cuda":
        report["peakMiB"] = round(torch.cuda.max_memory_allocated() / 1048576, 3)
    report.update(selected=None, decision="stop-before-audit")
    out.mkdir(parents=True, exist_ok=True)
    fit.dump(out / "pooled.json", pool)
    report["pooledSha"] = fit.digest(out / "pooled.json")
    if ranked:
        _, _, chosen = min(ranked)
        fit.dump(out / "chosen.json", chosen)
        report.update(
            selected=chosen["version"],
            sha=fit.digest(out / "chosen.json"),
            decision="locked",
            chosenDev={
                k: check(src, chosen, plan["gates"], intervals=True)
                for k, src in dev.items()
            },
        )
    fit.dump(out / "lock.json", report)
    print(report["decision"], report["selected"])


def audit(root, archives, data, frozen, out):
    from phlegon_transfer_report import retrieve

    trial = read(out / "lock.json")
    if (
        trial.get("decision") != "locked"
        or not trial.get("selected")
        or (out / "results.json").exists()
    ):
        raise ValueError("One new audit requires a development winner")
    for path, field in (("chosen.json", "sha"), ("pooled.json", "pooledSha")):
        if fit.digest(out / path) != trial[field]:
            raise ValueError("Locked model changed")
    plan, v2, sets, report = load_development(root, archives, data, frozen)
    if any(trial[k] != v for k, v in report.items()):
        raise ValueError("Locked data, plan or reference changed")
    base, chosen = read(out / "pooled.json"), read(out / "chosen.json")
    if chosen["version"] != trial["selected"]:
        raise ValueError("Version mismatch")
    names = plan["buildings"]["audit"]
    frames, sources = {}, {}
    for building in names:
        rows, count = retrieve(archives, data, EDGE, chosen["keys"], extra=[building])
        frames.update(count)
        sources[building] = baselines(rows, base, v2)
    separate(
        *(rows for part in sets.values() for rows in part.values()),
        *(v[0] for v in sources.values()),
    )
    metrics = {
        k: check(v, chosen, plan["gates"], intervals=True) for k, v in sources.items()
    }
    avg = balanced_test(list(sources.values()), chosen)
    positive = avg["gainVsPooledCI95"][0] > plan["gates"]["pairedLowerBound"]
    trial.update(
        audit=metrics,
        auditFrames=frames,
        balanced=avg,
        lockSha=fit.digest(out / "lock.json"),
        decision="validate-downstream"
        if positive and all(v["passed"] for v in metrics.values())
        else "research-only",
    )
    fit.dump(out / "results.json", trial)
    print(trial["decision"], avg, {k: v["failed"] for k, v in metrics.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "audit"))
    for name in ("opensurfaces", "archives", "data", "frozen", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    files = (args.opensurfaces, args.archives, args.data, args.frozen, args.out)
    if args.action == "fit":
        train(*files, args.device)
    else:
        audit(*files)
