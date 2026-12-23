"""Phlegon 2.2 to 2.4. Locked fit, retrospective MIT check, one fresh author audit.

The original admission rules and raw confidence are preserved. The taper
limits how far we can move a high-confidence prediction, on either side.
No changes to the panel or to the raw material maps.
"""

import argparse
import json
import math
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from . import phlegon_cross as cross
else:
    import phlegon_cross as cross

PLANS = {
    k: Path(__file__).with_name("phlegon_" + k + "_plan.json")
    for k in ("bound", "partial", "cost")
}
fit, read = cross.fit, cross.read


def cap(confidence, maximum, taper):
    if not 0 <= confidence <= 1 or not 0 < maximum <= 1 or not 0 <= taper < 1:
        raise ValueError("Invalid taper arguments")
    return maximum * (1 - taper * min(1.0, max(0.0, (confidence - 0.55) / 0.4)))


def correction(confidence, prediction, limit, blend, scale):
    if not (
        0 <= confidence <= 1
        and 0 <= prediction <= 1
        and 0 < limit <= 1
        and 0 <= blend < 1
        and 0 < scale <= 1
    ):
        raise ValueError("Invalid correction")
    delta = confidence - prediction
    if delta > 0:
        delta *= 1.0 - blend * math.exp(-((delta / scale) ** 2))
    return round(confidence - min(limit, max(-limit, delta)), 3)


def predict(rows, model):
    # Deliberately separate from the frozen 2.0 and 2.1 loaders. A 2.2 file
    # cannot be passed as a normal model: it contains a nested base model.
    base = model["base"]
    if model["version"].startswith("2.4.0-rc."):
        return cross.scores(rows, dict(base, maxChange=model["cap"]))
    if model["version"].startswith("2.3.0-rc."):
        full = dict(base, maxChange=1.0)
        return np.array(
            [
                correction(
                    r["confidence"],
                    fit.score(r, full),
                    model["cap"],
                    model["blend"],
                    model["scale"],
                )
                for r in rows
            ]
        )
    return np.array(
        [
            fit.score(
                r,
                dict(
                    base, maxChange=cap(r["confidence"], model["cap"], model["taper"])
                ),
            )
            for r in rows
        ]
    )


def asymmetric(rows, mass, coefficient):
    if not math.isfinite(coefficient) or coefficient < 1:
        raise ValueError("Invalid cost ratio")
    y = np.asarray([r["truth"] for r in rows], dtype=np.float64)
    if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
        raise ValueError("Invalid fraction")
    weight = 1 + (coefficient - 1) * y
    labels = [
        dict(r, truth=float(v))
        for r, v in zip(rows, coefficient * y / weight, strict=True)
    ]
    mass = np.asarray(mass) * weight
    return labels, mass / mass.sum()


def train(root, archives, data, frozen, out, device, policy="bound"):
    path = PLANS[policy]
    import torch

    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty directory")
    torch.set_num_threads(2)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.set_per_process_memory_fraction(0.07)
    plan, v2, groups, report = cross.load_development(root, archives, data, frozen)
    study = read(path)
    options = study["options"]
    version = study["version"]
    left, right = groups["train"].values()
    mass = cross.mixture(left, right)

    def build(mode, ridge, name):
        return fit.fit(left + right, mode, ridge, device, name, mass=mass)

    pool = build("pooled", 1.0, version + "-pooled")
    dev = {k: cross.baselines(rows, pool, v2) for k, rows in groups["dev"].items()}
    rules = dict(plan["gates"], minTrustedRetention=0.79)
    report.update(
        version=version,
        boundSha=fit.digest(path),
        backend=device,
        training={k: fit.basic(rows) for k, rows in groups["train"].items()},
        candidates=[],
        decision="stop-before-audit",
        selected=None,
        torch=str(torch.__version__),
        developmentLimits=rules,
    )
    ranked = []
    for ridge in options["ridge"]:
        if policy != "cost":
            base = build(options["mode"], ridge, version + "-ridge-" + str(ridge))
        dims = {
            "bound": ("cap", "taper"),
            "partial": ("cap", "blend", "scale"),
            "cost": ("cap", "positiveWeight"),
        }[policy]
        for args in product(*(options[k] for k in dims)):
            bounds = dict(zip(dims, args, strict=True))
            tag = version + "-rc." + str(len(report["candidates"]) + 1)
            if policy == "cost":
                samples, scaled = asymmetric(
                    left + right, mass, bounds["positiveWeight"]
                )
                base = fit.fit(
                    samples, options["mode"], ridge, device, tag + "-base", mass=scaled
                )
            model = dict(version=tag, base=base, **bounds)
            parts = {
                k: cross.check(src, model, rules, predict=predict)
                for k, src in dev.items()
            }
            rank = cross.rank(list(parts.values()))
            report["candidates"].append(
                dict(version=tag, ridge=ridge, **bounds, dev=parts, rank=rank)
            )
            if rank is not None:
                ranked.append((rank, tag, model))
            print(
                tag,
                [
                    (
                        k,
                        round(v["gainVsPooled"], 2),
                        round(v["retained"], 3),
                        v["failed"],
                    )
                    for k, v in parts.items()
                ],
            )
    if device == "cuda":
        report["peakMiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 3)
    out.mkdir(parents=True, exist_ok=True)
    fit.dump(out / "pooled.json", pool)
    report["pooledSha"] = fit.digest(out / "pooled.json")
    if ranked:
        chosen = min(ranked)[-1]
        fit.dump(out / "chosen.json", chosen)
        report.update(
            selected=chosen["version"],
            decision="locked",
            sha=fit.digest(out / "chosen.json"),
            chosenDev={
                k: cross.check(src, chosen, rules, intervals=True, predict=predict)
                for k, src in dev.items()
            },
        )
    fit.dump(out / "lock.json", report)
    print(report["decision"], report["selected"])


def verify(root, archives, data, frozen, out):
    locked = read(out / "lock.json")
    if locked["decision"] != "locked" or not locked["selected"]:
        raise ValueError("No candidate passed development")
    policy = next(p for p in PLANS.values() if read(p)["version"] == locked["version"])
    for path, key in (
        (policy, "boundSha"),
        (out / "chosen.json", "sha"),
        (out / "pooled.json", "pooledSha"),
    ):
        if fit.digest(path) != locked[key]:
            raise ValueError("Frozen inputs changed")
    plan, v2, groups, current = cross.load_development(root, archives, data, frozen)
    if any(v != locked[k] for k, v in current.items() if k != "version"):
        raise ValueError("Development data changed")
    chosen = read(out / "chosen.json")
    if chosen["version"] != locked["selected"]:
        raise ValueError("Wrong bound model")
    return locked, groups, plan, v2, chosen, read(out / "pooled.json")


def retrospective(root, archives, data, frozen, out):
    from phlegon_transfer_report import retrieve

    dst = out / "retrospective.json"
    if dst.exists():
        raise ValueError("Retrospective check already saved")
    locked, sets, plan, v2, model, pool = verify(root, archives, data, frozen, out)
    previous = [r for side in sets.values() for r in side.values()]
    parts = {}
    for b in plan["buildings"]["audit"]:
        rows, _ = retrieve(archives, data, cross.EDGE, set(v2["keys"]), extra=[b])
        cross.separate(*previous, rows)
        previous.append(rows)
        src = cross.baselines(rows, pool, v2)
        parts[b] = cross.check(
            src, model, plan["gates"], intervals=True, predict=predict
        )
        print(b, parts[b]["retained"], parts[b]["gainVsRaw"], parts[b]["failed"])
    fit.dump(
        dst,
        {
            "decision": "retrospective-only",
            "selected": locked["selected"],
            "lockSha": fit.digest(out / "lock.json"),
            "diagnostics": parts,
        },
    )


def fresh_index(root, incoming, plan):
    from phlegon_regions import unique_rows

    original = [
        json.loads(s) for s in (root / "sources.ndjson").read_text("utf8").splitlines()
    ]
    batch = [
        json.loads(s)
        for s in (incoming / "sources.ndjson").read_text("utf8").splitlines()
    ]
    rules = plan["fresh"]
    # Digest of the ordered independent index, recorded before opening labels.
    roster = json.dumps([(r["id"], r["uid"]) for r in batch], separators=(",", ":"))
    if (
        sha256(roster.encode()).hexdigest()
        != "2ebd11975eec015535e3e153b7abcc75df5004abdf23018261abb600e0158b26"
    ):
        raise ValueError("Unexpected author list or order")
    if len(batch) != rules["expected"] or len({r["uid"] for r in batch}) != len(batch):
        raise ValueError("Independent index changed")
    if {r["uid"] for r in batch} & {r["uid"] for r in original}:
        raise ValueError("Previously indexed photographer")
    allowed = batch[: rules["indexPrefix"]]
    if any(r["split"] != "fresh" for r in allowed):
        raise ValueError("Invalid prefix")
    data = []
    for row in original:
        path = root / "dms" / (str(row["id"]) + ".npz")
        if path.is_file():
            data.append(path)
    # Compare to all of the first study, including any near duplicates it skipped.
    if len(data) != 1322:
        raise ValueError("The original deduplication reference must be complete")
    history, hashes = thumbnails(data)
    safe = []
    shortlist = {r["id"] for r in unique_rows(incoming)[0]}
    for item in allowed:
        name = str(item["id"])
        path = incoming / "dms" / (name + ".npz")
        if (
            item["id"] not in shortlist
            or not (incoming / "claims" / (name + ".json")).exists()
        ):
            continue
        vec, digest = thumbnails([path])
        if not vec.size or digest & hashes or np.max(history @ vec[0]) > 0.974:
            continue
        safe.append(item)
    return safe


def thumbnails(paths):
    matrix, digests = [], set()
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            if int(z["edge"]) != 704:
                raise ValueError("Unexpected size")
            a = z["small"].astype(float)
            digests.add(z["sha"].item())
        if a.std() < 6:
            continue
        u = (a - a.mean()) / (a.std() * math.sqrt(a.size))
        matrix.extend((u.ravel(), u[:, ::-1].ravel()))
    return np.asarray(matrix), digests


def fresh(root, archives, data, frozen, out, incoming):
    dst = out / "independent.json"
    if dst.exists():
        raise ValueError("Independent results already recorded")
    locked, sets, plan, v2, model, pool = verify(root, archives, data, frozen, out)
    rules = read(
        next(p for p in PLANS.values() if read(p)["version"] == locked["version"])
    )
    items = fresh_index(root, incoming, rules)
    if len(items) < rules["fresh"]["minAvailable"]:
        raise ValueError("Insufficient independent coverage, no score")
    index = out / "fresh.ndjson"
    index.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in items), encoding="utf8"
    )
    parts, counts = fit.read(incoming, ["fresh"], index_path=index)
    if counts.get("fresh") != len(items):
        raise ValueError("Fresh claim files changed during validation")
    rows = [r for r in parts["fresh"] if r["key"] in model["base"]["keys"]]
    cross.separate(*(r for side in sets.values() for r in side.values()), rows)
    if len({r["author"] for r in rows}) < plan["gates"]["minGroups"]:
        raise ValueError("Insufficient independent groups, no score")
    result = cross.check(
        cross.baselines(rows, pool, v2),
        model,
        plan["gates"],
        intervals=True,
        predict=predict,
    )
    for key in ("gainVsPooledCI95", "gainVsRawCI95"):
        if result[key][0] <= 0:
            result["failed"].append(key)
    result["passed"] = not result["failed"]
    report = {
        "selected": locked["selected"],
        "lockSha": fit.digest(out / "lock.json"),
        "counts": counts,
        "indexSha": fit.digest(index),
        "audit": result,
        "decision": "research-only",
    }
    fit.dump(dst, report)
    print(result["n"], result["gainVsRaw"], result["gainVsPooled"], result["failed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "retrospective", "fresh"))
    for name in ("opensurfaces", "archives", "data", "frozen", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--fresh", type=Path)
    p.add_argument("--policy", choices=tuple(PLANS), default="bound")
    args = p.parse_args()
    paths = (args.opensurfaces, args.archives, args.data, args.frozen, args.out)
    if args.action == "fit":
        train(*paths, args.device, args.policy)
    elif args.action == "retrospective":
        retrospective(*paths)
    elif args.fresh:
        fresh(*paths, args.fresh)
    else:
        p.error("Pass --fresh for the new split")
