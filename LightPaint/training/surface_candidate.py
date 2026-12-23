"""Yggdrasil conditional background experiment. Fit first, evaluate the frozen JSON separately.

Only aggregate statistics, coefficients and synthetic parity checks are exported.
Read SURFACE-EXPERIMENT.md before running this against a new corpus.
"""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fit import FEATURES, SEED, dedupe, partition, weighted_quantile
from surfaces import HOLD, LABELS

FORMAT = "OysterLightLab/SurfaceConditional/1"
VERSION = "1.0.0"
TARGETS = LABELS["background"]
LIMITS = [[-255, 255], [0, 255], [0, 255], [-510, 510], [-255, 255]]
TERMS = ["q25-q05", "q75-q25", "q95-q75", "q99-q95", "center-border",
         "topBottom", "sideGap", "chroma", "chroma90-chroma", "colorSpread"]
COMPATIBLE = ["q05", "q25", "q50", "q75", "q95", "q99", "center", "border",
              "topBottom", "sideGap", "redBlue", "chroma", "chroma90", "colorSpread"]
POLICY = dict(minimumMeanImprovementPct=2., minimumPerTargetPct=0.,
              minimumWidthImprovementPct=1., minimumCoverage=.40, maximumCoverage=.60)
MAIN = "clean12-base"
ART = "art-clean"
EXTERNAL = "clean12-external"
ASSETS = Path(__file__).resolve().parents[1] / "assets"
EXPERIMENT = Path(__file__).resolve().parent


def load(file):
    return json.loads(file.read_text("utf-8-sig"))


def records(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write(file, data, compact=False):
    file.parent.mkdir(exist_ok=True, parents=True)
    style = dict(separators=(",", ":")) if compact else dict(indent=2)
    file.write_bytes((json.dumps(data, ensure_ascii=False, allow_nan=False, **style)+"\n").encode())


def split(source, author):
    if source == EXTERNAL:
        return "external"
    part = partition(author)
    return "artHoldout" if source == ART and part != "train" else part


def audit(root):
    # Only identity / split metadata. Never collect image paths or return identifiers.
    groups, works = {}, {}
    hashes, ids = [], set()
    for source in (MAIN, ART, EXTERNAL):
        for r in records(root / (source+"-obs.ndjson")):
            part = split(source, r["author"])
            if (not r["author"] or not r["work"] or not r["id"] or r["id"] in ids
                    or groups.setdefault(r["author"], part) != part
                    or works.setdefault(r["work"], r["author"]) != r["author"]):
                raise ValueError("Duplicate ID, conflicting author or overlapping partitions")
            ids.add(r["id"])
            hashes.append({k: r[k] for k in ("bytesHash", "hash", "mirror")})
    if len(list(dedupe(hashes))) != len(hashes):
        raise ValueError("Duplicate or near-duplicate including mirrored copies")
    return dict(images=len(ids), accounts=len(groups), works=len(works), hammingThreshold=4,
                collisions=0, overlappingGroups=0, overlappingWorks=0)


def design(scene):
    # Do not use the whole-frame medians that enter relativeLuma or relativeRB.
    # No person mask, region measurements, publication data or identity fields.
    a, b, _, d, e, f, g, h, i, j, _, l, p, q = scene
    return [b-a, d-b, e-d, f-e, g-h, i, j, l, p-l, q]


def background(root, parts):
    data = {key: [] for key in parts}
    for source in (MAIN, ART, EXTERNAL):
        if source == EXTERNAL and "external" not in data:
            continue
        obs = records(root / (source+"-obs.ndjson"))
        values = records(root / (source+"-surfaces.ndjson"))
        for r, v in zip(obs, values, strict=True):
            if any(r[k] != v[k] for k in ("id", "author", "source")):
                raise ValueError("Unaligned surface and frame observations")
            part = split(source, r["author"])
            if part not in data:
                continue
            x = r["scene"]
            if len(x) != len(FEATURES) or not np.isfinite(x).all():
                raise ValueError("Invalid frame features")
            for label, target in v["background"].items():
                if len(target) != len(TARGETS) or not np.isfinite(target).all():
                    raise ValueError("Invalid background target")
                data[part].append((r["author"], label, target, x))
    return data


def materials(root, test=False):
    # Exactly the same 25-light sequences and separate buildings as the base model.
    result = {"test": []} if test else {"train": [], "validation": []}
    for row in records(root/"realIllumination"/("test.ndjson" if test else "train.ndjson")):
        if row["directions"] != 25:
            raise ValueError("Missing material observations")
        part = "test" if test else "validation" if row["group"] in HOLD else "train"
        for label, y in row["materials"].items():
            result[part].append((row["group"], label, y, None))
    return result


def arrays(rows, model, base):
    groups, labels, y, x = map(np.asarray, zip(*rows, strict=True))
    expected = np.stack([model.get(k, base) for k in labels])
    return groups, labels, y, x, expected


def weight(groups):
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return counts[index]**(-.5)


def bands(rows):
    groups, _, y, _ = map(np.asarray, zip(*rows, strict=True))
    return weighted_quantile(y, weight(groups)).round(3)


def reference(rows, baseline, family):
    # Refit class priors independently. Fail if the published model is not from these inputs.
    expected = baseline[family]
    targets = LABELS[family]
    if expected["features"] != targets:
        raise ValueError("This experiment expects all five baseline metrics to be active")
    by_label = defaultdict(list)
    for row in rows:
        by_label[row[1]].append(row)
    minimum, required = (40, 15) if family == "background" else (28, 4)
    fitted = {}
    for label, cases in by_label.items():
        groups = len({r[0] for r in cases})
        if len(cases) < minimum or groups < required:
            continue
        q = bands(cases)
        record = dict(regions=len(cases), groups=groups, bands=dict(zip(targets, q.tolist(), strict=True)))
        if record != expected["classes"].get(label):
            raise ValueError("Numeric disagreement with base "+family+" model")
        fitted[label] = q
    if set(fitted) != set(expected["classes"]):
        raise ValueError("Mismatched base model vocabulary")
    return fitted, bands(rows)


def robust(x, y, w, prior, strength, threshold):
    # Six fixed IRLS steps for Huber loss. The prior is a shared response across labels.
    beta = prior
    penalty = strength*np.eye(x.shape[1])
    for _ in range(6):
        a = w/np.maximum(1., np.abs(y-x@beta)/threshold)
        z = x.T*a
        beta = np.linalg.solve(z@x + penalty, z@y + strength*prior)
    return beta


def normalized(scene, center, scale):
    z = (np.array([design(row) for row in scene])-center)/scale
    x = np.column_stack([np.ones(len(z)), z.clip(-3, 3)])
    # Keep the static class distribution for flat images and unusual combinations.
    eligible = ((np.abs(z) >= 3).sum(1) < 3) & (scene[:, 4]-scene[:, 0] >= 25)
    return x, eligible


def fit(rows, classes, baseline, versions):
    groups, labels, y, scene, current = arrays(rows, classes, baseline)
    features = np.array([design(row) for row in scene])
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1.)
    x, _ = normalized(scene, center, scale)
    w = weight(groups)
    zero = np.zeros(x.shape[1])
    # No validation or test data set scale, coefficients, widths or outlier thresholds.
    medians, spread = np.zeros_like(y), np.ones_like(y)
    parameters = {key: [] for key in sorted(classes)}
    width = []
    supported = np.isin(labels, list(classes))
    for j, name in enumerate(TARGETS):
        threshold = max(1., (baseline[j, 2]-baseline[j, 0])*.32)
        prior = robust(x, y[:, j]-current[:, j, 1], w, zero, 80., threshold)
        for key in parameters:
            take = labels == key
            wk = weight(groups[take])
            beta = robust(x[take], y[take, j]-classes[key][j, 1], wk, prior, 160., threshold)
            residual = y[take, j]-x[take]@beta
            q = weighted_quantile(residual[:, None], wk)[0]
            beta[0] += q[1]
            medians[take, j] = x[take]@beta
            spread[take, j] = max(1., (q[2]-q[0])*.5)
            parameters[key].append(dict(beta=beta.round(8).tolist(),
                                        fixed=(q[[0, 2]]-q[1]).round(8).tolist()))
        # Compare fixed width with a shared, image-dependent scale per target.
        abs_resid = np.abs(y[:, j]-medians[:, j])/spread[:, j]
        gamma = robust(x[supported], abs_resid[supported], w[supported], zero, 160., 1.5)
        width.append(gamma.round(8).tolist())
        scaled = (y[:, j]-medians[:, j])/np.clip(x@gamma, .55, 1.55)
        for key in parameters:
            take = labels == key
            q = weighted_quantile(scaled[take, None], weight(groups[take]))[0]
            offsets = np.array([min(0., q[0]), max(0., q[2])])
            parameters[key][j]["scaled"] = offsets.round(8).tolist()
    return dict(name="Yggdrasil", format=FORMAT, version=VERSION, compatible=versions,
                input=FEATURES, terms=TERMS, targets=TARGETS, limits=LIMITS,
                center=center.round(8).tolist(), scale=scale.round(8).tolist(),
                width=width, classes=parameters)


def compact(model, dynamic):
    keep = "scaled" if dynamic else "fixed"
    result = {**model, "classes": {}, "width": model["width"] if dynamic else None}
    for key, rows in model["classes"].items():
        result["classes"][key] = [r["beta"]+r[keep] for r in rows]
    return result


def infer(scene, labels, old, model):
    x, ok = normalized(scene, model["center"], model["scale"])
    ok &= np.isin(labels, list(model["classes"]))
    scale = np.ones((len(x), len(TARGETS)))
    if model["width"] is not None:
        scale = np.clip(x@np.asarray(model["width"]).T, .55, 1.55)
    pred = old.copy()
    for key, params in model["classes"].items():
        use = (labels == key) & ok
        a = np.asarray(params)
        y = x[use]@a[:, :-2].T
        pred[use, :, 0] = y+scale[use]*a[:, -2]
        pred[use, :, 1] = y
        pred[use, :, 2] = y+scale[use]*a[:, -1]
    lo, hi = np.asarray(model["limits"]).T
    return np.clip(pred, lo[:, None], hi[:, None]), int(ok.sum())

def mean_by_group(values, groups):
    names, ix, counts = np.unique(groups, return_inverse=True, return_counts=True)
    a = np.zeros((len(names), values.shape[1]))
    np.add.at(a, ix, values)
    return a/counts[:, None]


def change(better, earlier):
    return (1-better/np.maximum(earlier, 1e-8))*100


def metrics(groups, truth, pred):
    error = truth[:, :, None]-pred
    pinball = np.maximum(error*[.25, .50, .75], -error*[.75, .50, .25])
    covered = (error[:, :, 0] >= 0) & (error[:, :, 2] <= 0)
    return (mean_by_group(abs(error[:, :, 1]), groups),
            mean_by_group(pinball.mean(2), groups).mean(0),
            covered.mean(0))


def paired(old, new):
    # Resample entire accounts, including every photo and every region from each account.
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(20):
        idx = rng.integers(0, len(old), (100, len(old)))
        samples.extend(change(new[idx].mean(1), old[idx].mean(1)).mean(1))
    return np.percentile(samples, [2.5, 97.5]).round(3).tolist()


def score(rows, classes, baseline, model=None, with_ci=False):
    groups, labels, y, x, old = arrays(rows, classes, baseline)
    fixed = np.broadcast_to(baseline, old.shape)
    reference = metrics(groups, y, fixed)[0].mean(0)
    old_err, old_pin, old_cover = metrics(groups, y, old)
    previous = old_err.mean(0)
    result = dict(regions=len(rows), groups=len(old_err),
                  covered=int(np.isin(labels, list(classes)).sum()),
                  fixedMAE=reference.round(4).tolist(), v1MAE=previous.round(4).tolist(),
                  v1ReductionVsFixedPct=round(float(change(previous, reference).mean()), 4))
    if model is None:
        return result
    pred, used = infer(x, labels, old, model)
    errors, pinball, cover = metrics(groups, y, pred)
    current = errors.mean(0)
    gain = change(current, previous)
    prob = change(pinball, old_pin)
    result.update(conditionalRegions=used, candidateMAE=current.round(4).tolist(),
                  reductionVsV1Pct=gain.round(4).tolist(),
                  meanReductionVsV1Pct=round(float(gain.mean()), 4),
                  meanReductionVsFixedPct=round(float(change(current, reference).mean()), 4),
                  v1Pinball=old_pin.round(4).tolist(), candidatePinball=pinball.round(4).tolist(),
                  pinballReductionVsV1Pct=prob.round(4).tolist(),
                  meanPinballReductionVsV1Pct=round(float(prob.mean()), 4),
                  v1Coverage=old_cover.round(4).tolist(), candidateCoverage=cover.round(4).tolist(),
                  groupsImproved=(errors < old_err).sum(0).tolist())
    if with_ci:
        result["paired95CIvsV1Pct"] = paired(old_err, errors)
    return result


def count(rows):
    return dict(regions=len(rows), groups=len({r[0] for r in rows}))


def evidence(model):
    # All hand-constructed frame measurements. No observation vector is exported.
    examples = [
        ("wall", [5, 40, 90, 163, 196, 230, 135, 68, 37, 20, -5, 36, 91, 84]),
        ("floor", [10, 37, 63, 84, 146, 177, 51, 82, -35, 50, 2, 24, 63, 42]),
        ("tree", [16, 51, 98, 158, 196, 236, 52, 77, 40, 8, -8, 11, 56, 69]),
        ("sky", [15, 31, 77, 144, 213, 251, 63, 90, 85, 14, 33, 41, 83, 105]),
    ]
    cases = []
    for key, scene in examples:
        if key not in model["classes"]:
            continue
        out, used = infer(np.array([scene]), np.array([key]), np.zeros((1, 5, 3)), model)
        if used:
            cases.append(dict(label=key, scene=scene, expected=out[0].round(8).tolist()))
    return cases


def check_versions(surface, portrait):
    if (surface["format"] != "OysterLightLab/SurfaceLight/1" or surface["quantiles"] != [.25, .5, .75]
            or FEATURES != COMPATIBLE or portrait["features"] != FEATURES
            or portrait["format"] != "OysterLightLab/PortraitLight/1"):
        raise ValueError("This baseline does not expose the expected observation schema")
    return dict(surfaceFormat=surface["format"], surfaceVersion=surface["version"],
                portraitFormat=portrait["format"], portraitVersion=portrait["version"])


def disjoint(*sets):
    seen = set()
    for rows in sets:
        groups = {row[0] for row in rows}
        if seen.intersection(groups):
            raise ValueError("Repeated group in comparison")
        seen.update(groups)


def passes(s):
    return (s["meanReductionVsV1Pct"] >= POLICY["minimumMeanImprovementPct"]
            and min(s["reductionVsV1Pct"]) >= POLICY["minimumPerTargetPct"]
            and min(s["pinballReductionVsV1Pct"]) >= 0
            and min(s["candidateCoverage"]) >= POLICY["minimumCoverage"]
            and max(s["candidateCoverage"]) <= POLICY["maximumCoverage"])


def train(args):
    base, portrait = load(args.surface), load(args.portrait)
    versions = check_versions(base, portrait)
    audits = audit(args.root)
    data = background(args.root, ["train", "validation"])
    disjoint(*data.values())
    priors, fixed = reference(data["train"], base, "background")
    material = materials(args.root)
    disjoint(*material.values())
    classes, constant = reference(material["train"], base, "materials")
    raw = fit(data["train"], priors, fixed, versions)
    static, adaptive = compact(raw, False), compact(raw, True)
    validation = data["validation"]
    a, b = [score(validation, priors, fixed, candidate) for candidate in (static, adaptive)]
    width_gain = change(np.asarray(b["candidatePinball"]), np.asarray(a["candidatePinball"]))
    use_adaptive = (passes(b) and width_gain.mean() >= POLICY["minimumWidthImprovementPct"]
                    and width_gain.min() >= 0)
    choice = adaptive if use_adaptive else static
    tested = score(validation, priors, fixed, choice, True)
    accepted = passes(tested)
    report = dict(name="Yggdrasil", format=FORMAT, version=VERSION, compatible=versions,
                  stage="frozen" if accepted else "rejected", audit=audits, policy=POLICY,
                  background=dict(targets=TARGETS, train=count(data["train"]), classes=len(priors),
                                  widths=dict(fixedPinball=a["candidatePinball"],
                                              adaptivePinball=b["candidatePinball"],
                                              relativeGainPct=width_gain.round(4).tolist(),
                                              choice="adaptive" if use_adaptive else "fixed"),
                                  validation=tested),
                  materials=dict(targets=LABELS["materials"], train=count(material["train"]),
                                 classes=len(classes),
                                 validation=score(material["validation"], classes, constant)),
                  v1Digest=sha(base), validationPassed=accepted)
    if accepted:
        if args.model.exists():
            raise ValueError("Choose a new file to preserve the previous frozen model")
        report["modelDigest"] = sha(choice)
        report["syntheticChecks"] = evidence(choice)
        write(args.model, choice, compact=True)
    write(args.report, report)
    print("Validation", json.dumps(tested))
    print("Width", report["background"]["widths"], "accepted", accepted)


def evaluate_frozen(args):
    report, model = load(args.report), load(args.model)
    base, portrait = load(args.surface), load(args.portrait)
    if (report["stage"] != "frozen" or not report["validationPassed"]
            or sha(model) != report["modelDigest"] or sha(base) != report["v1Digest"]
            or check_versions(base, portrait) != model["compatible"] or audit(args.root) != report["audit"]):
        raise ValueError("Expected frozen, approved model and unmodified baseline")
    data = background(args.root, ["train", "validation", "test", "artHoldout", "external"])
    disjoint(*data.values())
    classes, fixed = reference(data["train"], base, "background")
    if score(data["validation"], classes, fixed, model, True) != report["background"]["validation"]:
        raise ValueError("Frozen validation figures no longer reproduce")
    material = {**materials(args.root), **materials(args.root, test=True)}
    disjoint(*material.values())
    priors, constant = reference(material["train"], base, "materials")
    for key in ("test", "artHoldout", "external"):
        stats = score(data[key], classes, fixed, model, True)
        report["background"][key] = stats
        print(key, json.dumps(stats))
    report["materials"]["test"] = score(material["test"], priors, constant)
    report["stage"] = "evaluated"
    write(args.report, report)
    print("Material reference", report["materials"]["test"])


def verify(args):
    """Compare the installed Node evaluator against Python. No fitting, no writes."""
    import subprocess
    import cv2 as cv

    from extract import context
    from segment import pixels

    cv.setNumThreads(1)
    report, model = load(args.report), load(args.model)
    base, portrait = load(args.surface), load(args.portrait)
    if (report["stage"] != "evaluated" or sha(model) != report["modelDigest"]
            or sha(base) != report["v1Digest"] or check_versions(base, portrait) != model["compatible"]
            or audit(args.root) != report["audit"]):
        raise ValueError("The candidate or the baseline has changed")
    data = background(args.root, ["train", "validation", "test", "artHoldout", "external"])
    classes, fixed = reference(data["train"], base, "background")

    # Only local processes see packed scene features or small grids; no image IDs are passed.
    def node(payload, code):
        proc = subprocess.run(
            ["node", "-e", "const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));"+code],
            cwd=ASSETS.parent, input=json.dumps(payload, separators=(",", ":")),
            capture_output=True, text=True, timeout=90, check=True,
        )
        return json.loads(proc.stdout)

    maximum = 0.
    total = supported = active = 0
    for part, rows in data.items():
        groups, labels, y, x, old = arrays(rows, classes, fixed)
        pred, used = infer(x, labels, old, model)
        got = node(list(zip(x.tolist(), labels.tolist(), strict=True)), """
            const candidate=require('./lib/surface-conditional');
            const result=input.map(([scene,label])=>{
              const detail=candidate.inspect(scene,label);
              return detail?[detail.basis==='conditional',Object.values(detail.bands)]:null;
            });
            process.stdout.write(JSON.stringify(result));
        """)
        known = np.isin(labels, list(classes))
        if not np.array_equal(known, [r is not None for r in got]) or used != sum(
                1 for r in got if r and r[0]):
            raise ValueError("JS and Python disagree on eligible rows")
        output = np.array([r[1] for r in got if r is not None])
        maximum = max(maximum, float(np.max(np.abs(output-pred[known]))))
        if maximum > 1e-6 or not np.isfinite(output).all():
            raise ValueError("JS and Python disagree on quantile estimates")
        total += len(rows)
        active += used
        supported += int(known.sum())
        if part == "train":
            continue
        if score(rows, classes, fixed, model, True) != report["background"][part]:
            raise ValueError("The observations do not reproduce the frozen report")
        if part == "test":
            for label in sorted(classes):
                take = labels == label
                if not take.any():
                    continue
                now = metrics(groups[take], y[take], pred[take])[0]
                before = metrics(groups[take], y[take], old[take])[0]
                delta = change(now.mean(0), before.mean(0))
                print("Test diagnostic", label, int(take.sum()), "regions", len(now),
                      "groups", round(float(delta.mean()), 3))
        if part == "validation":
            # Post-freeze stress tests only. Neither experiment changes any weights.
            rng = np.random.default_rng(SEED)
            for mode in ("neutralCenterBorder", "shuffleWithinClass"):
                query = x.astype(float)
                if mode == "neutralCenterBorder":
                    query[:, 6] = query[:, 7]+model["center"][4]
                else:
                    for label in sorted(classes):
                        take = np.flatnonzero(labels == label)
                        query[take] = query[rng.permutation(take)]
                changed = infer(query, labels, old, model)[0]
                g = change(metrics(groups, y, changed)[0].mean(0), metrics(groups, y, old)[0].mean(0))
                print("Validation diagnostic", mode, round(float(g.mean()), 4), g.round(3).tolist())
    print("Regions", total, "supported", supported, "conditional", active, "maximum delta", maximum)

    grids = []
    for source in (MAIN, ART, EXTERNAL):
        manifest = list(records(args.root/(source+".ndjson")))
        obs = list(records(args.root/(source+"-obs.ndjson")))
        for i in np.linspace(0, len(manifest)-1, min(32, len(manifest)), dtype=int):
            pic = pixels(args.root, manifest[i])
            if obs[i]["id"] != manifest[i]["id"] or context(pic) != obs[i]["scene"]:
                raise ValueError("Image and measured scene have diverged")
            h, w = pic.shape[:2]
            points = 2*np.arange(48)+1
            grid = pic[np.ix_(h*points//96, w*points//96)]
            grids.append([obs[i]["scene"], grid.ravel().tolist()])
    delta = node(grids, """
        const portrait=require('./lib/portrait');
        const differences=input.map(([scene,rgb])=>{
          const data=new Uint8ClampedArray(4*48*48);
          for(let i=0;i<48*48;i++)data.set([rgb[3*i],rgb[3*i+1],rgb[3*i+2],255],4*i);
          const check=portrait.observe({width:48,height:48,data}).scene;
          return Math.max(...check.map((v,i)=>Math.abs(v-scene[i])));
        });
        process.stdout.write(JSON.stringify(Math.max(...differences)));
    """)
    if delta != 0:
        raise ValueError("Disagreement on the 14 scene measurements")
    print("Photograph grids", len(grids), "maximum feature delta", delta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "test", "verify"])
    p.add_argument("root", type=Path, help="Private corpus directory")
    p.add_argument("--report", type=Path, default=EXPERIMENT/"surface-candidate-validation.json")
    p.add_argument("--model", type=Path, default=ASSETS/"surface-conditional.json")
    p.add_argument("--surface", type=Path, default=ASSETS/"surface-model.json")
    p.add_argument("--portrait", type=Path, default=ASSETS/"portrait-model.json")
    args = p.parse_args()
    if len({f.resolve() for f in (args.report, args.model, args.surface, args.portrait)}) != 4:
        p.error("Use different paths for models and report")
    if args.stage == "fit" and args.report.exists():
        p.error("Choose a new --report path, to keep the published results")
    {"fit": train, "test": evaluate_frozen, "verify": verify}[args.stage](args)


if __name__ == "__main__":
    main()
