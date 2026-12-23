"""Separate light-weight tree, grass, sky research head on public woodland scenes."""

import argparse
from hashlib import sha256
from pathlib import Path

from eous_hd_fit import backend, estimate
from eous_hd_metrics import Frame, grouped, totals
from eous_hd_model import frozen, predict
from eous_wood_data import (
    PLAN,
    authorized,
    np,
    pixels,
    read,
    reference,
    require,
    resized,
    source,
    spec,
    stamp,
    write,
)
from eous_wood_views import cache

# isort: split
import eous

TARGETS = spec()["targets"]
MAP = np.zeros(256, np.uint8)
for code, name in enumerate(("tree", "grass", "sky"), 1):
    MAP[TARGETS[name]] = code
ALLOW = MAP > 0
ALLOW[TARGETS["allowedOther"]] = True
require(not ALLOW[12], "Keep person untouched")
TERMS = eous.TERMS + [
    f"{base}_{label}" for base in ("base", "other") for label in ("background", "tree", "grass", "sky")
]


def eligible(views):
    a, b = views["a"], views["b"]
    return np.flatnonzero(ALLOW[a] & ALLOW[b] & (MAP[a] != MAP[b]))


def input_matrix(rgb, views, rows):
    x = eous.sparse(rgb, views, rows)
    basis = np.eye(4, dtype=np.float32)
    return np.column_stack(
        [x, basis[MAP[views["a"].ravel()[rows]]], basis[MAP[views["b"].ravel()[rows]]]]
    )


def apply(views, loc):
    a, p = views["a"].copy(), views["p"].copy()
    first, second = a.ravel()[loc], views["b"].ravel()[loc]
    require(np.all(ALLOW[first] & ALLOW[second] & (MAP[first] != MAP[second])), "Forbidden change")
    a.flat[loc] = second
    p.flat[loc] = views["q"].ravel()[loc]
    require(np.array_equal(a == 12, views["a"] == 12), "Changed portrait")
    return a, p


def train_inputs(job, rows):
    cfg = spec()["training"]
    x, y, w = [], [], []
    with source(job) as src:
        for i, row in enumerate(rows, 1):
            rgb = pixels(src, row)
            views = cache(job, row, 1920)
            truth = reference(src, row)
            loc = eligible(views)
            a, b = [MAP[views[k].ravel()[loc]] == truth.ravel()[loc] for k in ("a", "b")]
            indices = np.flatnonzero(a ^ b)
            if not len(indices):
                continue
            seed = int(sha256((row["image"] + str(cfg["seed"])).encode()).hexdigest()[:16], 16)
            take = np.random.default_rng(seed).choice(
                indices, min(len(indices), cfg["perImage"]), replace=False
            )
            x.append(input_matrix(rgb, views, loc[take]))
            y.append(b[take].astype(np.float32))
            w.append(np.full(len(take), 1 / len(take), np.float32))
            if i % 20 == 0:
                print("Woodland inputs", i, len(rows), flush=True)
    inputs, labels, weight = map(np.concatenate, (x, y, w))
    require(
        inputs.shape == (len(labels), len(TERMS)) and np.isfinite(inputs).all(), "Bad fine-class inputs"
    )
    support = dict(
        frames=len(rows),
        usable=len(x),
        samples=len(labels),
        shareAlternate=float(np.average(labels, weights=weight)),
        views=read(job / "wood/views-train.json"),
    )
    return inputs, labels, weight / weight.mean(), support


def inputs(job):
    """Materialize only training disagreements before a short, low-memory GPU slot."""
    manifest = authorized(job)
    rows = manifest["rows"]["train"]
    dest = job / "wood"
    require(
        not (dest / "lock.json").exists() and not (dest / "training.json").exists(),
        "Study already fitted",
    )
    path = dest / "fit-inputs.npz"
    proof = path.with_suffix(".json")
    if not proof.exists():
        x, y, w, summary = train_inputs(job, rows)
        pending = path.with_suffix(".partial")
        with pending.open("wb") as f:
            np.savez(f, x=x, y=y, w=w)
        pending.replace(path)
        write(
            proof,
            dict(
                plan=PLAN,
                terms=TERMS,
                manifest=stamp(rows),
                digest=sha256(path.read_bytes()).hexdigest(),
                summary=summary,
            ),
        )
        print("Woodland prepared", summary["samples"], "pixels", summary["usable"], "images", flush=True)
        return x, y, w, summary
    rec = read(proof)
    require(
        rec["plan"] == PLAN
        and rec["terms"] == TERMS
        and rec["manifest"] == stamp(rows)
        and rec["summary"]["views"] == read(dest / "views-train.json")
        and rec["digest"] == sha256(path.read_bytes()).hexdigest(),
        "Unverified training inputs",
    )
    with np.load(path, allow_pickle=False) as src:
        x, y, w = src["x"], src["y"], src["w"]
    require(
        x.shape == (len(y), len(TERMS))
        and len(y) == len(w) == rec["summary"]["samples"]
        and np.isfinite(x).all()
        and np.isin(y, [0, 1]).all()
        and np.isfinite(w).all()
        and (w > 0).all(),
        "Invalid training cache",
    )
    return x, y, w, rec["summary"]


def fit(job, device):
    dest = job / "wood"
    x, y, w, summary = inputs(job)
    cfg = spec()["training"]
    torch = backend(device)
    summary.update(provider=device, torch=str(torch.__version__), history={})
    for kind in cfg["variants"]:
        weights, trace = estimate(torch, device, kind, x, y, w, cfg=cfg, terms=TERMS, protocol=PLAN)
        write(dest / (kind + ".json"), weights)
        summary["history"][kind] = trace
    if device == "cuda":
        summary.update(
            name=torch.cuda.get_device_name(),
            reservedMiB=int(torch.cuda.max_memory_reserved() // 2**20),
            peakMiB=int(torch.cuda.max_memory_allocated() // 2**20),
        )
        torch.cuda.empty_cache()
    write(dest / "training.json", summary)


def cpu_control(job):
    """Repeat training on CPU without touching the official run, selection or held data."""
    dest = job / "wood"
    target = dest / "cpu-control.json"
    require(not target.exists(), "CPU comparison already present")
    x, y, w, summary = inputs(job)
    cfg = spec()["training"]
    torch = backend("cpu")
    summary.update(
        provider="cpu", torch=str(torch.__version__), history={}, diagnostic=True, protocol=PLAN
    )
    for kind in cfg["variants"]:
        weights, trace = estimate(torch, "cpu", kind, x, y, w, cfg=cfg, terms=TERMS, protocol=PLAN)
        summary["history"][kind] = trace
        # Save only paired training-set probabilities. These do not drive selection.
        with (dest / f"cpu-training-{kind}.npy").open("wb") as f:
            np.save(f, predict(weights, x, terms=TERMS), allow_pickle=False)
        print("CPU control", kind, trace["bce"][0], trace["bce"][-1], flush=True)
    write(target, summary)


def cpu_comparison(job):
    """Describe sensitivity to device and shuffle on training data only."""
    dest = job / "wood"
    check = read(dest / "cpu-control.json")
    primary = read(dest / "training.json")
    require(
        check["diagnostic"]
        and check["protocol"] == PLAN
        and check["provider"] == "cpu"
        and primary["provider"] == "cuda",
        "Expected independent CPU and CUDA runs",
    )
    require(
        all(primary[k] == check[k] for k in ("frames", "samples", "views", "usable")),
        "Changed population",
    )
    path = dest / "fit-inputs.npz"
    require(
        sha256(path.read_bytes()).hexdigest() == read(path.with_suffix(".json"))["digest"],
        "Corrupt fit data",
    )
    with np.load(path, allow_pickle=False) as src:
        x = src["x"]
    metrics = {}
    for name in spec()["training"]["variants"]:
        saved = np.load(dest / f"cpu-training-{name}.npy", allow_pickle=False)
        weights = read(dest / (name + ".json"))
        require(primary["history"][name]["digest"] == stamp(weights), "Modified model")
        actual = predict(weights, x, terms=TERMS)
        require(
            saved.shape == actual.shape == (primary["samples"],)
            and np.isfinite(saved).all()
            and np.all((saved >= 0) & (saved <= 1)),
            "Unpaired output",
        )
        gap = np.abs(actual - saved)
        metrics[name] = dict(
            meanAbsoluteGap=float(gap.mean()),
            p95AbsoluteGap=float(np.percentile(gap, 95)),
            decisions={
                str(c): float(((actual >= c) != (saved >= c)).mean())
                for c in spec()["training"]["thresholds"]
            },
            cpuLoss=check["history"][name]["bce"][-1],
            cudaLoss=primary["history"][name]["bce"][-1],
        )
    result = dict(
        planned=PLAN,
        samples=primary["samples"],
        metrics=metrics,
        note="Training rows only. CPU and CUDA permutations differ, so this is a sensitivity check, not inference equivalence or independent validation.",
    )
    write(dest / "cpu-comparison.json", result)
    print("CPU comparison", result, flush=True)


def score(original, rows):
    names, ref = grouped(original)
    keys, estimate = grouped(rows)
    require(
        keys == names and [r["sequence"] for r in rows] == [r["sequence"] for r in original],
        "Unequal groups",
    )

    def compare(ix=None):
        a, b = totals(ref, ix), totals(estimate, ix)
        return {k: np.asarray(b[k] - v).tolist() for k, v in a.items()}

    days = []
    for i in range(len(names)):
        pair = compare(np.array([[i]]))
        days.append({k: v[0] for k, v in pair.items()})
    return dict(
        images=len(rows),
        groups=len(names),
        baseline={k: np.asarray(v).tolist() for k, v in totals(ref).items()},
        candidate={k: np.asarray(v).tolist() for k, v in totals(estimate).items()},
        delta=compare(),
        sequences=days,
        counts={k: sum(r[k] for r in rows) for k in ("valid", "changed", "fixed", "broken", "person")},
    )


def decide(row, fixed, *, audit):
    cut = spec()["gates"]
    d = row["delta"]
    tests = dict(
        count=row["images"] >= cut["minSamplesAudit" if audit else "minSamplesDevelopment"],
        meanIoU=d["meanIoU"] >= cut["minMeanIoU"],
        f1=d["f1"] >= cut["minF1"],
        accuracy=d["accuracy"] >= cut["minPixel"],
        worst=min(d["iou"]) >= cut["minPerTarget"],
        band=d["edgeAccuracy"] >= cut["minBand"],
        person=row["counts"]["person"] == cut["person"],
        fixedMean=d["meanIoU"] - fixed["delta"]["meanIoU"] >= cut["minVsFixed"],
        fixedF1=d["f1"] - fixed["delta"]["f1"] >= cut["minVsFixed"],
    )
    if audit:
        tests["sequenceConsistency"] = row["groups"] == 2 and all(
            v["meanIoU"] >= 0 and v["f1"] >= 0 for v in row["sequences"]
        )
    row.update(checks=tests, passed=all(tests.values()), score=d["meanIoU"] + d["f1"])
    return row


def evaluate(job, rows, heads, choices, *, audit=False):
    comparison = {}
    summary = {k: {} for k in choices}
    with source(job) as src:
        for size in (1920, 1800):
            raw, old = [], []
            results = {k: [] for k in choices}
            for i, row in enumerate(rows, 1):
                rgb = resized(pixels(src, row), size)
                truth = resized(reference(src, row), size)
                views = cache(job, row, size)
                frame = Frame(truth, views["a"], row["sequence"], mapping=MAP)
                raw.append(frame.evaluate(views["a"], views["p"]))
                loc = eligible(views)
                scores = {k: np.empty(len(loc), np.float32) for k in ["experiment100", *heads]}
                for j in range(0, len(loc), 49152):
                    part = slice(j, j + 49152)
                    x = input_matrix(rgb, views, loc[part])
                    scores["experiment100"][part] = eous.gate(frozen(), x[:, : len(eous.TERMS)])
                    for key, head in heads.items():
                        scores[key][part] = predict(head, x, terms=TERMS)
                old.append(frame.evaluate(*apply(views, loc[scores["experiment100"] >= 0.65])))
                for k, (kind, threshold) in choices.items():
                    take = loc[scores[kind] >= threshold]
                    results[k].append(frame.evaluate(*apply(views, take)))
                if i % 10 == 0:
                    print("Woodland scoring", size, i, len(rows), flush=True)
            fixed = score(raw, old)
            comparison[str(size)] = fixed
            for key, batch in results.items():
                item = decide(score(raw, batch), fixed, audit=audit)
                summary[key][str(size)] = item
                print("Woodland", size, key, item["passed"], item["delta"], flush=True)
    merged = {
        k: dict(
            resolutions=values,
            kind=choices[k][0],
            threshold=choices[k][1],
            score=min(r["score"] for r in values.values()),
            passed=all(r["passed"] for r in values.values()),
        )
        for k, values in summary.items()
    }
    return merged, comparison


def select(job):
    manifest = authorized(job)
    dest = job / "wood"
    require(not (dest / "lock.json").exists(), "Already selected")
    training = read(dest / "training.json")
    cfg = spec()["training"]
    heads = {k: read(dest / (k + ".json")) for k in cfg["variants"]}
    for k, head in heads.items():
        require(
            stamp(head) == training["history"][k]["digest"] and head["protocol"] == PLAN,
            "Changed fine-class head",
        )
    choices = {f"{k}-{t:.2f}": (k, t) for k in heads for t in cfg["thresholds"]}
    dev, comparison = evaluate(job, manifest["rows"]["development"], heads, choices)
    accepted = [k for k, v in dev.items() if v["passed"]]
    best = max(accepted or list(dev), key=lambda k: dev[k]["score"])
    candidate = dict(weights=heads[dev[best]["kind"]], threshold=dev[best]["threshold"])
    lock = dict(
        protocol=PLAN,
        stage="sealed",
        name=best,
        passed=dev[best]["passed"],
        weights=stamp(candidate),
        decision=stamp(dev),
    )
    report = dict(
        version=spec()["id"],
        design=spec(),
        index=manifest["summary"],
        training=training,
        development=dev,
        researchLinear=comparison,
        lock=lock,
        audited=False,
        enabled=False,
    )
    write(dest / "selected.json", candidate)
    write(dest / "result.json", report)
    write(dest / "lock.json", lock)
    print("Woodland sealed", lock, flush=True)


def audit(job):
    manifest = authorized(job, audit=True)
    dest = job / "wood"
    report = read(dest / "result.json")
    candidate = read(dest / "selected.json")
    name = report["lock"]["name"]
    kind = candidate["weights"]["kind"]
    out, comparison = evaluate(
        job,
        manifest["rows"]["audit"],
        {kind: candidate["weights"]},
        {name: (kind, candidate["threshold"])},
        audit=True,
    )
    report.update(audited=True, confirmation=out[name], researchLinearConfirmation=comparison)
    write(dest / "result.json", report)
    print("Woodland audited", out[name]["passed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["inputs", "cpu-check", "cpu-compare", "fit", "select", "audit"])
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    job = args.root / "eous-hd"
    if args.action == "inputs":
        inputs(job)
    elif args.action == "cpu-check":
        cpu_control(job)
    elif args.action == "cpu-compare":
        cpu_comparison(job)
    elif args.action == "fit":
        fit(job, args.device)
    elif args.action == "select":
        select(job)
    else:
        audit(job)
