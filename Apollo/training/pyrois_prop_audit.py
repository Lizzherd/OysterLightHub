"""Frozen pre-processing, selection and scoring for opaque-object review."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyrois_evaluate as official
import pyrois_guard_audit as old
import pyrois_prop as branch
import pyrois_prop_capture as cap
from pyrois_guard import VERSION, propose
from pyrois_guard_data import data, digest

OUT = "prop-screen-2"
CONTROL = {"cheek": [1], "eye": [2], "lip": [6, 7]}
TAGS = ("held", "worn", "hand", "eye", "cheek", "lip", "object")
BASE = "merged"
PRIOR = "guard1"


def inputs(root):
    names = [
        "pyrois_prop.py",
        "pyrois_prop_capture.py",
        "pyrois_prop_data.py",
        "pyrois_prop_audit.py",
        "pyrois_prop_fit.py",
        "pyrois_guard.py",
        "pyrois_guard_inspect.py",
        "pyrois_guard_audit.py",
        "pyrois_guard_hands.py",
        "pyrois_guard_scan.py",
        "pyrois_evaluate.py",
    ]
    return {
        "version": branch.VERSION,
        "plan": cap.src.PROTOCOL,
        "annotations": cap.LOCK,
        "sourceCode": {k: digest(Path(__file__).with_name(k)) for k in names},
        "capture": data.read(root / "pyrois-lab" / OUT / "capture.json"),
    }


def original(root, part):
    model = cap.low.inference.Models(adapters=False)
    hands = cap.Hands(root / "pyrois-lab" / "handpose")
    mapping = {
        "heldObject": "held",
        "headpiece": "worn",
        "hand": "hand",
        "cheekControl": "cheek",
        "eyeControl": "eye",
    }
    for ex in old.src.examples(root, part):
        view = old.fetch(ex)
        y, x = ex["where"]
        location = model.sif_face(ex["rgb"])
        hint = cap.projected_fingers(hands.infer(ex["rgb"], ex["det"]), ex["where"])
        view.update(
            window=np.array([x.start, y.start, x.stop, y.stop]),
            det=np.asarray(ex["det"]),
            points=np.asarray(location["points"] if location else []),
            fingers=hint,
        )
        masks = {mapping[k]: v for k, v in ex["masks"].items() if k in mapping}
        yield ex, view, masks


def labelled(root, part):
    for ex in cap.subjects(root, part):
        view = cap.load(cap.dest(root, part, ex), ex)
        if view["state"] != "ok":
            yield ex, view, None
            continue
        x, y, x1, y1 = view["window"]
        if part == "screen":
            yield ex, view, ex["masks"]
        else:
            mapping = official.SYN if ex["render"] else official.REAL
            val = ex["labels"][y:y1, x:x1]
            labels = mapping[val]
            tissue = (labels >= 1) & (labels <= 7)
            yield (
                ex,
                view,
                {
                    "facial": tissue,
                    "skin": labels == 1,
                    "eye": labels == 3,
                    "lip": np.isin(labels, [6, 7]),
                    "other": ~tissue & (val != 255),
                    "glasses": labels == 8,
                },
            )


def sample_into(out, view, rgb, probes, bag, rng):
    info = branch.evidence(view, rgb)
    if not info["area"]:
        return
    x, y = info["xs"], info["ys"]
    for region, target, mass in probes:
        idx = np.flatnonzero(region[y, x])
        if len(idx) == 0:
            continue
        # Sample at most 96 per labelled region. Each contributes the same
        # mass within a class, independent of crop or annotation size.
        if len(idx) > 96:
            idx = rng.choice(idx, size=96, replace=False)
        X = info["features"][idx]
        Y = np.full(len(idx), target, np.float64)
        weight = np.full(len(idx), mass / len(idx), np.float64)
        out.append((X, Y, weight))
        bag["regions"] += 1
        bag["positiveRegions" if target else "controlRegions"] += 1


def train_data(root):
    work = root / "pyrois-lab" / OUT
    if (work / "freeze-prop.json").exists():
        raise ValueError("Frozen decision")
    rng = np.random.default_rng(6142)
    samples = []
    bag = Counter()
    # Stage 1 uses only the former 56-frame development group plus 24
    # full-label material controls. Stage 2 uses the former 59-frame group.
    for ex, v, m in original(root, "dev"):
        bag["cosFrames"] += 1
        positive = [(m[k], 1, 2.0 if k == "held" else 1.0) for k in ["held", "worn"] if k in m]
        control = [(m[k], 0, 1.0) for k in ["eye", "cheek"] if k in m]
        sample_into(samples, v, ex["rgb"], positive + control, bag, rng)
    for ex, v, m in labelled(root, "development"):
        bag["labelFrames"] += 1
        if m is None:
            continue
        valid = m["facial"]
        difficult = valid & ((v["body"] != 1) | (v["gear"] != 11))
        sample_into(
            samples,
            v,
            ex["rgb"],
            [(valid, 0, 1.0), (difficult, 0, 2.0), (m["eye"], 0, 3.0), (m["lip"], 0, 2.0)],
            bag,
            rng,
        )
    x, y, w = [np.concatenate(t) for t in zip(*samples, strict=True)]
    for pos in (0, 1):
        w[y == pos] *= 0.5 / np.sum(w[y == pos])
    bag.update({"positivePixels": int(y.sum()), "negativePixels": int(len(y) - y.sum())})
    if bag["positiveRegions"] < 5:
        raise ValueError("Insufficient annotated objects")
    np.savez(work / "input.npz", x=x, y=y, w=w)
    data.write(work / "fit.json", {"provenance": inputs(root), "rows": dict(bag)})
    print(dict(bag), flush=True)


def choices(view, rgb, weights, modes):
    original = view["merged"]
    previous = propose(view, mode="corroborated", fingers=view["fingers"], experiment=VERSION)
    blank = np.zeros_like(original, bool)
    out = {BASE: blank, PRIOR: blank if previous is None else previous > 0}
    info = branch.evidence(view, rgb)
    for name in modes:
        mask = branch.propose(info, weights, experiment=branch.VERSION, mode=name)
        out[name] = blank if mask is None else mask
    return out


def describe(values, accounts):
    grouped = defaultdict(list)
    for hit, total, key in values:
        grouped[key].append(hit / total)
    if not grouped:
        return {"frames": 0, "authors": 0}
    rates = {k: float(np.mean(v)) for k, v in grouped.items()}
    accounts.update(rates)
    return {
        "frames": len(values),
        "authors": len(grouped),
        "count": sum(r[0] for r in values),
        "total": sum(r[1] for r in values),
        "accountRate": float(np.mean(list(rates.values()))),
    }


def score(root, weights, modes, stage):
    src = original(root, "test") if stage == "freeze" else labelled(root, "screen")
    table = defaultdict(lambda: defaultdict(list))
    stats = Counter()
    impact = defaultdict(Counter)
    people = set()
    for ex, v, masks in src:
        stats["frames"] += 1
        people.add(ex["author"])
        if masks is None:
            stats["missing"] += 1
            continue
        stats["omitted"] += int(ex.get("omitted", 0))
        options = choices(v, ex["rgb"], weights, modes)
        mat = v["merged"]
        face = (mat >= 1) & (mat <= 7)
        kinds = [masks[k] for k in ["held", "worn"] if k in masks]
        if kinds:
            masks["object"] = np.logical_or.reduce(kinds)
        for k, sel in masks.items():
            interest = np.isin(mat, CONTROL[k]) if k in CONTROL else face
            for name, omit in options.items():
                table[name][k].append(
                    (int((sel & interest & ~omit).sum()), int(sel.sum()), ex["author"])
                )
        for name, omit in options.items():
            impact[name].update(
                {
                    "held": int(omit.sum()),
                    "facial": int((face & v["samePerson"]).sum()),
                    "advice": int(omit.any()),
                }
            )
    accounts = defaultdict(lambda: defaultdict(dict))
    summary = {
        mode: {name: describe(rows[name], accounts[mode][name]) for name in TAGS}
        for mode, rows in table.items()
    }
    intervals = {}
    for mode in modes:
        intervals[mode] = {}
        for key in TAGS:
            rows = accounts[mode][key]
            if not rows:
                continue
            diff = np.asarray([100 * (accounts[BASE][key][a] - r) for a, r in rows.items()])
            result = {
                "authors": len(diff),
                "points": float(diff.mean()),
                "affected": int((diff > 0).sum()),
            }
            if len(diff) >= 10:
                rng = np.random.default_rng(192357)
                means = diff[rng.integers(len(diff), size=(2000, len(diff)))].mean(1)
                result["percentiles95"] = np.quantile(means, [0.025, 0.975]).tolist()
            intervals[mode][key] = result
    stats["authors"] = len(people)
    return {"support": dict(stats), "summary": summary, "impact": dict(impact), "paired": intervals}


def dense(root, weights, modes, part):
    rows = defaultdict(lambda: defaultdict(Counter))
    counts = defaultdict(Counter)
    for ex, v, masks in labelled(root, part):
        group = "render" if ex["render"] else "photo"
        counts[group]["frames"] += 1
        if masks is None:
            counts[group]["missing"] += 1
            continue
        for name, omit in choices(v, ex["rgb"], weights, modes).items():
            area = (v["merged"] >= 1) & (v["merged"] <= 7) & v["samePerson"]
            effects = rows[group][name]
            effects["advice"] += int(omit.any())
            for k, m in masks.items():
                held = omit & area & m
                effects[k + "Total"] += int((area & m).sum())
                effects[k + "Held"] += int(held.sum())
                effects[k + "Frames"] += int(held.any())
    return {
        "counts": {k: dict(v) for k, v in counts.items()},
        "impact": {k: dict(v) for k, v in rows.items()},
    }


def change(summary, mode, category, reference=BASE):
    ref = summary[reference][category]
    return (
        100 * (ref["accountRate"] - summary[mode][category]["accountRate"])
        if ref["frames"]
        else None
    )


def freeze(root):
    lab = root / "pyrois-lab" / OUT
    path = lab / "freeze-prop.json"
    if path.exists():
        raise ValueError("Already frozen")
    fit = data.read(lab / "fit.json")
    if fit["provenance"] != inputs(root):
        raise ValueError("Changed branch")
    weights = data.read(lab / "params.json")
    if weights["data"] != data.sha(lab / "input.npz"):
        raise ValueError("Wrong features")
    group = score(root, weights, branch.MODES, "freeze")
    full = dense(root, weights, branch.MODES, "development")
    scores = {}
    for k in branch.MODES:
        delta = change(group["summary"], k, "object")
        sparse = sum(change(group["summary"], k, g) for g in ("cheek", "eye"))
        risks = [
            100 * x[k][m + "Held"] / max(1, x[k][m + "Total"])
            for x in full["impact"].values()
            for m in ("facial", "eye", "lip")
        ]
        scores[k] = {
            "points": delta,
            "controlLoss": sparse,
            "maxDenseLoss": max(risks),
            "objective": delta - 5 * sparse - 3 * max(risks),
        }
    selected = max(scores, key=lambda k: scores[k]["objective"])
    record = {
        "version": branch.VERSION,
        "enabled": False,
        "stage": "freeze",
        "fit": fit,
        "experiment": weights,
        "chosen": selected,
        "scores": scores,
        "sparse": group,
        "full": full,
    }
    data.write(lab / "prop-development.json", record)
    data.write(
        path,
        {
            "version": branch.VERSION,
            "choice": selected,
            "report": digest(lab / "prop-development.json"),
            "weights": digest(lab / "params.json"),
        },
    )
    print(selected, scores, flush=True)


def confirm(root):
    lab = root / "pyrois-lab" / OUT
    seal = data.read(lab / "freeze-prop.json")
    dev = data.read(lab / "prop-development.json")
    choice = dev["chosen"]
    weights = dev["experiment"]
    if (
        inputs(root) != dev["fit"]["provenance"]
        or choice != seal["choice"]
        or digest(lab / "prop-development.json") != seal["report"]
        or digest(lab / "params.json") != seal["weights"]
    ):
        raise ValueError("Development mismatch")
    group = score(root, weights, [choice], "confirm")
    full = dense(root, weights, [choice], "control")
    if group["support"]["frames"] != 64 or sum(c["frames"] for c in full["counts"].values()) != 36:
        raise ValueError("Incomplete independent review")
    a = group["summary"]
    n = a[BASE]
    gates = {
        "objects": n["object"]["frames"] >= 12
        and n["object"]["authors"] >= 10
        and n["held"]["frames"] >= 8,
        "noMissing": not group["support"].get("missing", 0) and not group["support"]["omitted"],
        "overMerged": change(a, choice, "object") >= 10,
        "overPrevious": change(a, choice, "object", PRIOR) >= 5,
    }
    for k in CONTROL:
        gates[k] = n[k]["frames"] >= 10 and change(a, choice, k) <= 1
    for label, views in full["impact"].items():
        for k in ["facial", "eye"]:
            one = views[choice]
            gates[label + "_" + k] = (
                one[k + "Total"] > 0 and one[k + "Held"] <= 0.005 * one[k + "Total"]
            )
    answer = {
        "version": branch.VERSION,
        "stage": "confirm",
        "enabled": False,
        "gateChecks": gates,
        "positiveEvidence": all(gates.values()),
        "seal": seal,
        "sparse": group,
        "full": full,
    }
    data.write(lab / "prop-confirmation.json", answer)
    print(gates, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["prepare", "freeze", "confirm"])
    args = parser.parse_args()
    {"prepare": train_data, "freeze": freeze, "confirm": confirm}[args.stage](args.root)
