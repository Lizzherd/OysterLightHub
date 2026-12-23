"""Compare stand-alone Pyrois, default merged Apollo and local review masks.

Development selects an optional proposal. Complete independent measurement only
after the fixed review plan and the candidate implementation have been locked.
No publishing individual image scores, paths, coordinates or author labels.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pyrois_guard as guard
import pyrois_guard_data as src
import pyrois_guard_scan as scan
from inference import np
from pyrois_guard_hands import DIGEST, Hands, projected_fingers

HERE = Path(__file__).resolve().parent
BASE = "merged"
KINDS = guard.KINDS
CONTROLS = {"eyeControl": 2, "cheekControl": 1}
CATEGORIES = ["allOcclusions", "handOrProp", *src.cos.CFG["categories"], "eyeControl"]


def signature(root):
    modules = (
        "pyrois_guard.py",
        "pyrois_guard_scan.py",
        "pyrois_guard_hands.py",
        "pyrois_guard_data.py",
        "pyrois_guard_audit.py",
        "pyrois_cos.py",
    )
    return {
        "protocol": src.LOCK,
        "version": guard.VERSION,
        "hashes": {n: src.digest(HERE / n) for n in modules},
        "observations": {
            "development": src.cos.FROZEN,
            "developmentEyes": src.EYES_SHA,
            "independent": src.NEW_DIGEST,
        },
        "app": scan.configuration(),
        "optionalHands": DIGEST,
    }


def fetch(example):
    with np.load(example["cache"], allow_pickle=False) as record:
        scan.identity(record, example)
        view = dict(record)
    if scan.KINDS != KINDS or not guard.valid(view):
        raise ValueError("Invalid captured signals")
    if str(view["aethon"]) != "aethon-1.2.0":
        raise ValueError("Wrong body/gear fusion")
    if str(view["devices"]) != "ade2,clothes,face,human,locator,material,objects":
        raise ValueError("Missing branch")
    return view


def collapse(records):
    if not records:
        return {"frames": 0, "authors": 0}
    rates = defaultdict(list)
    labels = Counter()
    for record in records:
        rates[record["group"]].append(record["hit"] / record["total"])
        labels.update(record["counts"])
    total = sum(r["total"] for r in records)
    hits = sum(r["hit"] for r in records)
    return {
        "frames": len(records),
        "authors": len(rates),
        "total": total,
        "count": hits,
        "pixelRate": hits / total,
        "groupRate": float(np.mean([np.mean(g) for g in rates.values()])),
        "counts": dict(labels),
    }


def summarize(table):
    return {
        section: collapse([r for r in table if r["section"] == section]) for section in CATEGORIES
    }


def targets(masks):
    result = dict(masks)
    result["allOcclusions"] = np.logical_or.reduce(
        [m for k, m in masks.items() if k not in CONTROLS]
    )
    small = [m for k, m in masks.items() if k in ("hand", "heldObject")]
    if small:
        result["handOrProp"] = np.logical_or.reduce(small)
    return result


def inspect(view, modes, probes, meta, fingers):
    rows = defaultdict(list)
    changed = defaultdict(Counter)
    original = view[BASE]
    for mode in ("face", BASE, *modes):
        if mode in (BASE, "face"):
            grid = view[mode]
        else:
            code = guard.propose(view, experiment=guard.VERSION, mode=mode, fingers=fingers)
            if code is None:
                code = np.zeros_like(original)
                changed[mode]["abstained"] += 1
            active = code > 0
            grid = original.copy()
            grid[active] = len(KINDS)
            member = view["samePerson"]
            changed[mode]["face"] += int(
                np.count_nonzero(member & (original > 0) & (original <= 7))
            )
            changed[mode]["eyes"] += int(np.count_nonzero(member & (original == 2)))
            changed[mode]["eyesHeld"] += int(np.count_nonzero(active & (original == 2)))
            changed[mode]["held"] += int(active.sum())
            changed[mode]["framesHeld"] += int(active.any())
            for label, index in guard.REASONS.items():
                if index:
                    changed[mode][label] += int(np.count_nonzero(code == index))
        for name, mask in probes.items():
            pixels = grid[mask]
            if name in CONTROLS:
                hit = pixels == CONTROLS[name]
            else:
                hit = (pixels >= 1) & (pixels <= 7)
            out = Counter()
            for idx, n in enumerate(np.bincount(pixels)):
                if n:
                    out[KINDS[idx] if idx < len(KINDS) else "留待复核"] = int(n)
            rows[mode].append(
                {
                    **meta,
                    "section": name,
                    "hit": int(hit.sum()),
                    "total": len(pixels),
                    "counts": out,
                }
            )
    return rows, changed


def checks(summary, impact, mode):
    def gain(section):
        old = summary[BASE][section]
        new = summary[mode][section]
        return 100 * (old["groupRate"] - new["groupRate"]) if old["frames"] else None

    frames = summary[BASE]
    allg = gain("allOcclusions")
    hand = gain("handOrProp")
    eye = gain("eyeControl")
    cheek = gain("cheekControl")
    change = impact[mode]
    eyes = change["eyes"]
    loss = 100 * change["eyesHeld"] / eyes if eyes else None
    tests = {
        "support": frames["allOcclusions"]["frames"] >= 20
        and frames["allOcclusions"]["authors"] >= 15
        and frames["handOrProp"]["frames"] >= 10
        and frames["eyeControl"]["frames"] >= 15
        and frames["cheekControl"]["frames"] >= 15,
        "all": allg is not None and allg >= 3.0,
        "hand": hand is not None and hand >= 8.0,
        "eye": eye is not None and eye <= 1.0,
        "cheek": cheek is not None and cheek <= 1.0,
        "allEyes": loss is not None and loss <= 2.0,
    }
    return {
        "deltaPoints": {"all": allg, "hand": hand, "lostEye": eye, "lostCheek": cheek},
        "eyePixelsHeldPct": loss,
        "gates": tests,
        "pass": all(tests.values()),
    }


def paired_summary(rows, mode, section):
    # Resample authors as whole blocks. Do not treat neighbouring pixels as
    # independent measurements. This descriptive interval adds no test gate.
    by_group = defaultdict(list)
    for a, b in zip(rows[BASE], rows[mode], strict=True):
        if any(a[k] != b[k] for k in ("group", "section", "source", "total")):
            raise ValueError("Mismatched comparison")
        if a["section"] == section:
            by_group[a["group"]].append((a["hit"] - b["hit"]) / a["total"])
    if not by_group:
        return None
    values = 100 * np.asarray([np.mean(v) for v in by_group.values()])
    summary = {
        "authors": len(values),
        "reduced": int(np.count_nonzero(values > 0)),
        "unchanged": int(np.count_nonzero(values == 0)),
        "meanPoints": float(values.mean()),
    }
    if len(values) >= 10:
        rng = np.random.default_rng(123221)
        means = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
        summary["points95"] = np.quantile(means, [0.025, 0.975]).tolist()
    return summary


def report(root, part, modes, partial=False):
    directory = root / "pyrois-lab" / (src.DEV if part == "dev" else src.TEST)
    status = src.data.read(directory / "scan.json")
    if (
        status["split"] != part
        or status["protocol"] != src.LOCK
        or status["dependencies"] != scan.configuration()
        or status["collector"] != src.digest(Path(scan.__file__))
    ):
        raise ValueError("Scan provenance changed")
    use_hands = "corroborated" in modes
    detector = Hands(root / "pyrois-lab" / "handpose") if use_hands else None
    rows = defaultdict(list)
    effects = defaultdict(Counter)
    body_sources = defaultdict(Counter)
    overview = Counter()
    sources = set()
    for ex in src.examples(root, part):
        if partial and not ex["cache"].exists():
            continue
        sources.add(ex["source"])
        view = fetch(ex)
        overview["images"] += 1
        overview["missingFace"] += int(not view["matched"])
        overview["emptyDisks"] += ex["dropped"]
        allmasks = targets(ex["masks"])
        meta = {"group": ex["author"], "source": ex["source"]}
        fingers = None
        if detector:
            points = detector.infer(ex["rgb"], ex["det"])
            fingers = projected_fingers(points, ex["where"])
            overview["handHintFrames"] += int(fingers.any())
            overview["overlapHandFrames"] += int(
                "hand" in allmasks and np.any(fingers & allmasks["hand"])
            )
        current, modified = inspect(view, modes, allmasks, meta, fingers)
        for k, v in current.items():
            rows[k] += v
        for k, v in modified.items():
            effects[k].update(v)
        # A semantic conflict is observable only when the models both
        # returned labels in the same frame. Never convert a void to an object.
        for section, mask in allmasks.items():
            if section in CONTROLS:
                continue
            merged = (view["merged"] > 0) & (view["merged"] <= 7)
            face = (view["face"] > 0) & (view["face"] <= 7)
            body = view["body"]
            bc = view["bodyConfidence"]
            actual = mask & merged
            summary = body_sources[section]
            summary["mergedFace"] += int(actual.sum())
            summary["stillFacial"] += int((actual & face).sum())
            summary["noLongerFacial"] += int((mask & face & ~merged).sum())
            summary["newlyFacial"] += int((actual & ~face).sum())
            summary["overBodyHand"] += int((actual & (body == 13) & (bc > 0.48)).sum())
            summary["overBodyArm"] += int((actual & (body == 12) & (bc > 0.48)).sum())
            summary["overGlasses"] += int((actual & (body == 11) & (bc > 0.48)).sum())
            summary["overBodyAccessory"] += int(
                (actual & np.isin(body, (8, 9, 10, 11, 17)) & (bc > 0.48)).sum()
            )
    if not overview["images"]:
        raise ValueError("No available scans")
    by_mode = {k: summarize(v) for k, v in rows.items()}
    metrics = {mode: checks(by_mode, effects, mode) for mode in modes}
    return {
        "part": part,
        "capture": dict(overview),
        "summary": by_mode,
        "evidence": dict(body_sources),
        "impact": dict(effects),
        "metrics": metrics,
        "authorResampling": {
            mode: {section: paired_summary(rows, mode, section) for section in CATEGORIES}
            for mode in modes
        },
        "sources": {
            source: {k: summarize([r for r in v if r["source"] == source]) for k, v in rows.items()}
            for source in sorted(sources)
        },
    }


def rank(entry):
    scores = entry["deltaPoints"]
    return (
        entry["pass"],
        scores["lostCheek"] <= 1 and scores["lostEye"] <= 1,
        min(scores["all"] / 3, scores["hand"] / 8),
        scores["all"],
        scores["hand"],
    )


def run(root, stage):
    folder = root / "pyrois-lab" / src.DEV
    seal = folder / "guard-freeze.json"
    current = signature(root)
    if stage == "confirm":
        lock = src.data.read(seal)
        if (
            lock["signature"] != current
            or src.digest(folder / "guard-development.json") != lock["development"]
        ):
            raise ValueError("The proposal was not frozen")
        options = [lock["mode"]]
        result = report(root, "test", options)
    else:
        options = guard.MODES
        result = report(root, "dev", options, partial=stage == "partial")
    print(result["part"], result["capture"])
    for name in options:
        m = result["metrics"][name]
        print(
            name,
            {k: None if v is None else round(v, 2) for k, v in m["deltaPoints"].items()},
            m["pass"],
        )
    if stage == "partial":
        return
    selected = max(options, key=lambda k: rank(result["metrics"][k]))
    output = {
        "version": guard.VERSION,
        "signature": current,
        "selection": selected,
        "runtimeDefault": False,
        "meaning": "A hold pixel means defer to review. A decrease is reduction of proposed facial paint on sampled occluder pixels, not corrected segmentation, not recovered object labels and not aesthetic quality.",
        "result": result,
    }
    if stage == "freeze":
        if seal.exists():
            raise ValueError("Already frozen")
        src.data.write(folder / "guard-development.json", output)
        src.data.write(
            seal,
            {
                "signature": current,
                "mode": selected,
                "development": src.digest(folder / "guard-development.json"),
            },
        )
    elif stage == "confirm":
        src.data.write(folder / "guard-confirmation.json", output)
    print("Recorded", stage, selected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("stage", choices=["partial", "dev", "freeze", "confirm"])
    args = p.parse_args()
    run(args.private, args.stage)
