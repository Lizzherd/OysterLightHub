"""Fit the Thor background-lighting branch on immutable Yggdrasil partitions.

Fit uses only training and validation regions. Selection is blind to every
held-out target. Evaluate a frozen JSON separately; never fit on the audit.
"""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import surface_candidate as old
from fit import weighted_quantile
from thor_grid import TERMS as GRID_TERMS

FORMAT = "OysterLightLab/Thor/1"
TERMS = old.TERMS + GRID_TERMS
TARGETS = old.TARGETS
LIMITS = np.asarray(old.LIMITS)
WATCH = ("mountain", "rock", "railing")
FOLDS = 5
VERSIONS = ("1.1.0", "1.2.0", "1.3.0")
RULE = {
    "validationMinimumGainVsConditionalPct": 3.0,
    "validationMinimumPerTargetGainPct": -1.0,
    "validationMinimumMeanPinballGainPct": 1.5,
    "validationMinCoverage": 0.42,
    "validationMaxCoverage": 0.58,
    "validationWatchGroupMinimumGainPct": 0.0,
    "validationPositivePairedLowerBound": True,
    "choice": "mean of the relative improvements in author MAE and quantile loss",
}


def registry():
    static = old.load(old.ASSETS / "surface-model.json")
    portrait = old.load(old.ASSETS / "portrait-model.json")
    conditional = old.load(old.ASSETS / "surface-conditional.json")
    compatible = old.check_versions(static, portrait)
    if conditional.get("compatible") != compatible or conditional["version"] != "1.0.0":
        raise ValueError("Expected stable 1.0.0 conditional background reference")
    if conditional["targets"] != TARGETS or conditional["terms"] != old.TERMS:
        raise ValueError("Recheck the conditional reference schema")
    compatible.update(conditionalVersion=conditional["version"], conditionalFormat=conditional["format"])
    return static, conditional, compatible


def training_reference(root, static, conditional):
    ref = old.background(root, ["train"])["train"]
    classes, fallback = old.reference(ref, static, "background")
    versions = conditional["compatible"]
    reproduced = old.compact(old.fit(ref, classes, fallback, versions), conditional["width"] is not None)
    if old.sha(conditional) != old.sha(reproduced):
        raise ValueError("The frozen base cannot be reconstructed from these training rows")
    return classes, fallback


def load_data(root, splits):
    """Never use local target pixels, mask shapes, object luma or identities as regressors."""
    out = {key: [] for key in splits}
    source_dir = root / "thor-next"
    for source in (old.MAIN, old.ART, old.EXTERNAL):
        if source == old.EXTERNAL and "external" not in out:
            continue
        obs = old.records(root / (source + "-obs.ndjson"))
        regions = old.records(root / (source + "-surfaces.ndjson"))
        grids = old.records(source_dir / (source + "-context.ndjson"))
        for r, s, ctx in zip(obs, regions, grids, strict=True):
            key = old.split(source, r["author"])
            if key not in out:
                continue
            if (
                r["id"] != ctx["id"]
                or r["scene"] != ctx["scene"]
                or any(r[k] != s[k] for k in ("id", "author", "source"))
            ):
                raise ValueError("Scene observations, features and regions not aligned")
            for label, values in s["background"].items():
                out[key].append((r["author"], label, values, r["scene"], ctx["context"]))
    old.disjoint(*out.values())
    return out


class Dataset:
    def __init__(self, rows, classes, fallback):
        self.rows = rows
        self.groups, self.labels, self.y, self.scene, self.ctx = map(np.asarray, zip(*rows, strict=True))
        self.n = len(rows)
        self.features = np.column_stack(([old.design(r) for r in self.scene], self.ctx))
        if self.features.shape != (self.n, len(TERMS)) or self.y.shape[1] not in (4, 5):
            raise ValueError("Unexpected design matrix")
        if not np.isfinite(self.features).all() or not np.isfinite(self.y).all():
            raise ValueError("Non-finite observations")
        self.supported = np.isin(self.labels, list(classes))
        self.classes = sorted(classes)
        self.static = np.stack([classes.get(k, fallback) for k in self.labels])
        self.fixed = np.broadcast_to(fallback, self.static.shape)
        self.folds = np.array(
            [
                int(hashlib.sha256(("thor-r2/" + a).encode()).hexdigest()[:8], 16) % FOLDS
                for a in self.groups
            ]
        )

    def use(self, label):
        return self.labels == label


def standard(x, mean, std):
    raw = (x - mean) / std
    return np.column_stack((np.ones(len(raw)), raw.clip(-3.0, 3.0)))


def fit_centers(train, mask):
    """Robust pooled model and shrinkage towards it, refit inside author folds."""
    part = mask & train.supported
    scale_rows = train.features[part]
    mean = scale_rows.mean(0).round(9)
    std = np.maximum(0.01, scale_rows.std(0)).round(9)
    x = standard(train.features, mean, std)
    X = x[part]
    Y = train.y
    prior = np.zeros_like(Y)
    params = {}
    for name in train.classes:
        keep = train.use(name) & part
        if keep.sum() < 12:
            raise ValueError("Too few rows in a training fold")
        w = old.weight(train.groups[keep])
        med = weighted_quantile(Y[keep], w)[:, 1]
        prior[train.use(name)] = med
        params[name] = dict(static=med, params=[])
    w = old.weight(train.groups[part])
    spread = np.ptp(weighted_quantile(Y[part], w)[:, [0, 2]], axis=1)
    for j, s in enumerate(spread):
        delta = max(1.0, s * 0.275)
        pooled = old.robust(X, Y[part, j] - prior[part, j], w, np.zeros(X.shape[1]), 95.0, delta)
        for label in train.classes:
            take = train.use(label) & part
            wk = old.weight(train.groups[take])
            local = old.robust(x[take], Y[take, j] - prior[take, j], wk, pooled, 140.0, delta)
            err = Y[take, j] - x[take] @ local
            local[0] += weighted_quantile(err[:, None], wk)[0, 1]
            params[label]["params"].append(local)
    return mean, std, params


def crossfit(train):
    """Only held-out, same-training-pool predictions define the shrinkage and widths."""
    stat, local = np.zeros_like(train.y), np.zeros_like(train.y)
    folds = []
    for f in range(FOLDS):
        hold = (train.folds == f) & train.supported
        fit = train.folds != f
        assert not set(train.groups[hold]) & set(train.groups[fit])
        mean, std, pars = fit_centers(train, fit)
        folds.append({"fold": f, "groups": len(set(train.groups[hold])), "regions": int(hold.sum())})
        for label, row in pars.items():
            subset = train.use(label) & hold
            stat[subset] = row["static"]
            local[subset] = standard(train.features[subset], mean, std) @ np.array(row["params"]).T
    return stat, local, folds


def shrinkage(target, stat, prediction, groups):
    """Shrink each response toward its own class median using out-of-fold MAE.

    Add weak evidence for a partially pooled coefficient. A single small
    portfolio cannot turn an otherwise uncertain slope fully on or off.
    """
    alpha = np.linspace(0, 1, 9)
    sample = stat[:, :, None] + (prediction - stat)[:, :, None] * alpha
    cost = abs(target[:, :, None] - sample)
    n = len(set(groups))
    weight = old.weight(groups)
    loss = np.average(cost, axis=0, weights=weight)
    error = loss / np.maximum(1.0, loss[:, 0, None])
    penalty = 3.0 / max(20, n) * ((alpha - 0.5) ** 2)
    return alpha[np.argmin(error + penalty, axis=1)]


def adapt(train, mean, std, params, oof, use_blend, dynamic):
    stat, local = oof
    x = standard(train.features, mean, std)
    selected = {}
    target = train.y
    scaled = np.zeros_like(target)
    centered = np.zeros_like(target)
    alphas = {}
    for label in train.classes:
        take = train.use(label)
        groups = train.groups[take]
        alpha = (
            shrinkage(target[take], stat[take], local[take], groups)
            if use_blend
            else np.ones(len(TARGETS))
        )
        alphas[label] = alpha.tolist()
        beta = np.asarray(params[label]["params"]) * alpha[:, None]
        beta[:, 0] += params[label]["static"] * (1 - alpha)
        selected[label] = beta
        resid = target[take] - stat[take] - alpha * (local[take] - stat[take])
        width = np.maximum(
            2.0, np.ptp(weighted_quantile(resid, old.weight(groups))[:, [0, 2]], axis=1) / 2
        )
        scaled[take] = abs(resid) / width
        centered[take] = resid
    ok = train.supported
    gamma = np.zeros((len(TARGETS), x.shape[1]))
    gamma[:, 0] = 1.0
    if dynamic:
        w = old.weight(train.groups[ok])
        for j in range(len(TARGETS)):
            gamma[j] = old.robust(x[ok], scaled[ok, j], w, gamma[j], 180.0, 1.0)
    yscale = np.clip(x @ gamma.T, 0.55, 1.55)
    rows = {}
    for label in train.classes:
        take = train.use(label)
        w = old.weight(train.groups[take])
        offset = weighted_quantile(centered[take] / yscale[take], w)
        q = np.column_stack((np.minimum(0.0, offset[:, 0]), np.maximum(0.0, offset[:, 2])))
        rows[label] = np.column_stack((selected[label], q)).round(9).tolist()
    return rows, gamma.round(9).tolist(), alphas


def candidates(train, versions):
    of1, of2, folds = crossfit(train)
    mean, std, terms = fit_centers(train, np.ones(train.n, bool))
    versions_out = []
    for version, blend, dynamic in zip(VERSIONS, (False, True, True), (False, False, True), strict=True):
        params, width, alphas = adapt(train, mean, std, terms, (of1, of2), blend, dynamic)
        model = dict(
            name="Yggdrasil",
            branch="Thor",
            version=version,
            format=FORMAT,
            compatible=versions,
            terms=TERMS,
            targets=TARGETS,
            limits=LIMITS.tolist(),
            center=mean.tolist(),
            scale=std.tolist(),
            width=width,
            classes=params,
        )
        versions_out.append((model, dict(blend=blend, dynamic=dynamic, alpha=alphas)))
    return versions_out, folds


def infer(data, old_model, model):
    previous, _ = old.infer(data.scene, data.labels, data.static, old_model)
    x = standard(data.features, model["center"], model["scale"])
    _, apply = old.normalized(data.scene, old_model["center"], old_model["scale"])
    # Out-of-domain context must not extend the old conditional model's support.
    z = (data.features - model["center"]) / model["scale"]
    use = apply & data.supported & ((abs(z) >= 3.0).sum(1) < 5)
    new = previous.copy()
    widths = np.clip(x @ np.asarray(model["width"]).T, 0.55, 1.55)
    for k, rows in model["classes"].items():
        take = data.use(k) & use
        coef = np.asarray(rows)
        middle = x[take] @ coef[:, :-2].T
        new[take, :, 0] = middle + widths[take] * coef[:, -2]
        new[take, :, 1] = middle
        new[take, :, 2] = middle + widths[take] * coef[:, -1]
    return previous, np.clip(new, LIMITS[:, 0, None], LIMITS[:, 1, None]), use


def report(data, old_model, model, *, full=False):
    previous, new, used = infer(data, old_model, model)

    def compare(indices, details=False, interval=False):
        cols = data.y.shape[1]
        y = data.y[indices]
        groups = data.groups[indices]
        stats = [
            old.metrics(groups, y, a[indices, :cols]) for a in (data.fixed, data.static, previous, new)
        ]
        fixed, static, before, after = [s[0].mean(0) for s in stats]
        gain = old.change(after, before)
        pb = old.change(stats[3][1], stats[2][1])
        result = dict(
            regions=int(indices.sum()),
            groups=len(set(groups)),
            enabled=int(used[indices].sum()),
            supported=int(data.supported[indices].sum()),
            meanMAEGainPct=round(float(gain.mean()), 5),
            meanQuantileLossGainPct=round(float(pb.mean()), 5),
            meanMAEGainVsClassPct=round(float(old.change(after, static).mean()), 5),
            meanMAEGainVsFixedPct=round(float(old.change(after, fixed).mean()), 5),
        )
        if details:
            result.update(
                conditionalMAE=before.round(5).tolist(),
                newMAE=after.round(5).tolist(),
                gainByTargetPct=gain.round(5).tolist(),
                quantileGainByTargetPct=pb.round(5).tolist(),
                coverage=stats[3][2].round(5).tolist(),
                oldCoverage=stats[2][2].round(5).tolist(),
                oldPinball=stats[2][1].round(5).tolist(),
                pinball=stats[3][1].round(5).tolist(),
            )
        if interval:
            result["pairedIntervalPct"] = old.paired(stats[2][0], stats[3][0])
        return result

    out = compare(np.ones(data.n, bool), True, True)
    rare = np.isin(data.labels, WATCH)
    if rare.any():
        out["watch"] = compare(rare, True, True)
    if full:
        out["classes"] = {
            k: compare(data.use(k), interval=False) for k in data.classes if data.use(k).any()
        }
    return out


def passes(metrics):
    return (
        metrics["meanMAEGainPct"] >= RULE["validationMinimumGainVsConditionalPct"]
        and min(metrics["gainByTargetPct"]) >= RULE["validationMinimumPerTargetGainPct"]
        and metrics["meanQuantileLossGainPct"] >= RULE["validationMinimumMeanPinballGainPct"]
        and min(metrics["coverage"]) >= RULE["validationMinCoverage"]
        and max(metrics["coverage"]) <= RULE["validationMaxCoverage"]
        and metrics["watch"]["meanMAEGainPct"] >= RULE["validationWatchGroupMinimumGainPct"]
        and metrics["pairedIntervalPct"][0] > 0
    )


def print_scores(key, metrics):
    print(
        key,
        "vs conditional",
        metrics["meanMAEGainPct"],
        "quantile",
        metrics["meanQuantileLossGainPct"],
        "vs class",
        metrics["meanMAEGainVsClassPct"],
        "vs fixed",
        metrics["meanMAEGainVsFixedPct"],
        "watch",
        metrics.get("watch", {}).get("meanMAEGainPct"),
        "CI",
        metrics["pairedIntervalPct"],
        flush=True,
    )
    print("targets", metrics["gainByTargetPct"], "coverage", metrics["coverage"], flush=True)


def fit(root, folder):
    if folder.exists():
        raise ValueError("Choose a new output directory")
    base, conditional, versions = registry()
    checks = old.audit(root)
    classes, fallback = training_reference(root, base, conditional)
    split = load_data(root, ["train", "validation"])
    train = Dataset(split["train"], classes, fallback)
    validation = Dataset(split["validation"], classes, fallback)
    proposals, folds = candidates(train, versions)
    out = dict(
        name="Yggdrasil",
        branch="Thor",
        format=FORMAT,
        baseline=versions,
        policy=RULE,
        audit=checks,
        train=old.count(train.rows),
        classes=len(classes),
        targets=TARGETS,
        watch=list(WATCH),
        folds=folds,
        baselineDigest=old.sha(conditional),
        surfaceDigest=old.sha(base),
        candidates={},
    )
    best = None
    score = -np.inf
    folder.mkdir(exist_ok=False, parents=True)
    for model, choice in proposals:
        value = report(validation, conditional, model, full=True)
        version = model["version"]
        print_scores(version, value)
        allowed = passes(value)
        print("validation passed", allowed, flush=True)
        out["candidates"][version] = dict(
            validation=value,
            accepted=allowed,
            digest=old.sha(model),
            adaptive=choice["dynamic"],
            blend=choice["blend"],
        )
        old.write(folder / ("model-" + version + ".json"), model, compact=True)
        old.write(folder / ("shrinkage-" + version + ".json"), choice["alpha"])
        rank = 0.5 * (value["meanMAEGainPct"] + value["meanQuantileLossGainPct"])
        if allowed and rank > score:
            best, score = model, rank
    if best is None:
        out["stage"] = "rejected"
    else:
        out.update(stage="frozen", version=best["version"], modelDigest=old.sha(best))
        old.write(folder / "thor.json", best, compact=True)
    old.write(folder / "thor-validation.json", out)
    print("Selected", out.get("version", "none"))


def snapshot(folder):
    model = old.load(folder / "thor.json")
    summary = old.load(folder / "thor-validation.json")
    base, conditional, versions = registry()
    if not (
        summary["stage"] in ["frozen", "evaluated"]
        and model["compatible"] == versions
        and summary["modelDigest"] == old.sha(model)
        and summary["baselineDigest"] == old.sha(conditional)
        and summary["surfaceDigest"] == old.sha(base)
    ):
        raise ValueError("Model or base changed after selection")
    return model, summary, base, conditional


def evaluate(root, folder):
    model, summary, static, conditional = snapshot(folder)
    if summary["stage"] != "frozen":
        raise ValueError("Already evaluated")
    if old.audit(root) != summary["audit"]:
        raise ValueError("Corpus changed")
    classes, fallback = training_reference(root, static, conditional)
    splits = load_data(root, ["test", "external", "artHoldout"])
    for name, rows in splits.items():
        d = Dataset(rows, classes, fallback)
        value = report(d, conditional, model, full=True)
        print_scores(name, value)
        summary[name] = value
    summary["stage"] = "evaluated"
    old.write(folder / "thor-validation.json", summary)


def independent(root, folder, source):
    model, summary, static, conditional = snapshot(folder)
    if summary["stage"] != "evaluated":
        raise ValueError("Score the frozen candidate first")
    classes, fallback = training_reference(root, static, conditional)
    reports = list(old.records(source))
    sources = [old.MAIN, old.EXTERNAL, old.ART]
    if "blind" in summary:
        sources.extend(["odin13-train", "odin13-blind"])
    seen_hashes = {
        r["bytesHash"] for base in sources for r in old.records(root / (base + "-obs.ndjson"))
    }
    rows = []
    used = set()
    rejects = Counter()
    counts = Counter()
    for rec in reports:
        if rec["source"] != "Open Images v7" or rec["author"] in used:
            raise ValueError("Unexpected audit source")
        used.add(rec["author"])
        counts[rec["sample"]] += 1
        if rec["digest"] in seen_hashes:
            rejects["duplicate"] += 1
            continue
        seen_hashes.add(rec["digest"])
        if rec["reason"]:
            rejects[rec["reason"]] += 1
            continue
        for label, value in rec["background"].items():
            if len(value) != 4:
                raise ValueError("Expected nonportrait measurements")
            rows.append((rec["author"], label, value, rec["scene"], rec["context"]))
    data = Dataset(rows, classes, fallback)
    result = report(data, conditional, model, full=True)
    print_scores("Open Images", result)
    planned = list(old.records(source.parent / "candidates.ndjson"))
    downloaded = sum((source.parent / r["file"]).is_file() for r in planned)
    summary["openImages"] = dict(
        source="Open Images V7",
        version=model["version"],
        requested=len(planned),
        downloaded=downloaded,
        valid=len(reports),
        auditOnly=True,
        targets=TARGETS[:4],
        groupsBySearch=counts,
        maskBackend=Counter(r.get("backend", "cpu") for r in reports),
        skipped=rejects,
        actual=old.count(rows),
        metrics=result,
    )
    old.write(folder / "thor-validation.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "test", "external"])
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.action == "fit":
        fit(args.root, args.output)
    elif args.action == "test":
        evaluate(args.root, args.output)
    else:
        independent(args.root, args.output, args.root / "thor-next" / "photo-audit.ndjson")


if __name__ == "__main__":
    main()
