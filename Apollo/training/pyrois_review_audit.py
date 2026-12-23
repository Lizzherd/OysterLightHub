"""Development ranking, freeze and independent evaluation of text-only alerts.

All thresholds and development rankings exclude the new COS RGB labels. Only
aggregate counts, diagnostics and hashes of locked artifacts may be shared.
"""

import argparse
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean

import pyrois_prop_audit as prior
import pyrois_review_alert as alert
import pyrois_review_capture as capture
from pyrois_review_data import DIR, LOCK, data, digest

COS = ("former56", "former59", "former64")
FULL = ("photo", "render")
LABELS = ("negative", "held", "worn", "hand", "multiple")
HERE = Path(__file__).resolve().parent
METHOD = "Mean of account-macro sensitivities across retained development COS sets minus twice the larger full-label alert rate across LaPa and FaceSynthetics. Break ties in listed order. Controls only proxy false alarms on development. Report each COS set left out in turn. No independent label contributes to this selection."


def provenance(root):
    names = [
        "pyrois_review_alert.py",
        "pyrois_review_audit.py",
        "pyrois_review_capture.py",
        "pyrois_review_data.py",
        "pyrois_review_disjoint.py",
        "pyrois_review_plan.json",
    ]
    path = root / "pyrois-lab" / DIR / "capture.json"
    if data.read(path) != capture.settings() or capture.rv.CFG["version"] != alert.VERSION:
        raise ValueError("Different capture dependencies")
    return {
        "plan": LOCK,
        "marks": capture.LOCK,
        "sourceCode": {k: digest(HERE / k) for k in names},
        "prior": prior.inputs(root),
        "capture": capture.settings(),
        "optionalHands": prior.old.DIGEST,
    }


def wilson(hits, n):
    if not n:
        return None
    z = 1.959963984540054
    p = hits / n
    half = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    center = p + z * z / (2 * n)
    denom = 1 + z * z / n
    return [max(0.0, (center - half) / denom), min(1.0, (center + half) / denom)]


def metric(rows):
    """Ignore missing captures for rates, preserve missing and total counts."""
    groups = defaultdict(list)
    hits = matched = 0
    for author, vote in rows:
        if vote is None:
            continue
        hits += int(vote)
        matched += 1
        groups[author].append(int(vote))
    return {
        "scheduled": len(rows),
        "matched": matched,
        "missing": len(rows) - matched,
        "alerts": hits,
        "silent": matched - hits,
        "frameRate": hits / matched if matched else None,
        "frameWilson95": wilson(hits, matched),
        "accounts": len(groups),
        "accountRate": mean(mean(v) for v in groups.values()) if groups else None,
    }


def methods(rows):
    return {
        k: metric([(key, None if votes is None else votes[k]) for key, votes in rows])
        for k in alert.MODES
    }


def rank(table, exclude=None):
    scores = {}
    for k in alert.MODES:
        recall = mean(table[name][k]["accountRate"] for name in COS if name != exclude)
        penalty = max(table[name][k]["frameRate"] for name in FULL)
        scores[k] = {
            "meanRecall": recall,
            "maxProxyRate": penalty,
            "objective": recall - 2 * penalty,
        }
    best = max(alert.MODES, key=lambda k: scores[k]["objective"])
    return {"chosen": best, "scores": scores}


def score(v, rgb):
    if str(v.get("state", "ok")) != "ok" or not v.get("matched"):
        return None
    return alert.decisions(rgb, v)


def development(root):
    path = root / "pyrois-lab" / DIR
    seal = path / "freeze-review.json"
    if seal.exists():
        raise ValueError("Already frozen")
    inputs = provenance(root)
    table = {}
    pools = {}
    control = defaultdict(list)
    for k, part, total in zip(COS, ("dev", "test", "screen"), (56, 59, 64), strict=True):
        source = prior.original(root, part) if part != "screen" else prior.labelled(root, part)
        rows = []
        held = hand = count = 0
        for ex, view, masks in source:
            count += 1
            # An unmarked region has unknown status, never a negative.
            if masks is None and part == "screen":
                masks = ex["masks"]
            if not masks or not {"held", "hand"}.intersection(masks):
                continue
            held += int("held" in masks)
            hand += int("hand" in masks)
            rows.append((ex["author"], score(view, ex["rgb"])))
        if count != total or not rows:
            raise ValueError("Incomplete development group")
        pools[k] = {"screened": count, "withHeld": held, "withHand": hand, "withEither": len(rows)}
        table[k] = methods(rows)
        print(k, pools[k], flush=True)
    for part in ("development", "control"):
        for ex, view, _ in prior.labelled(root, part):
            k = "render" if ex["render"] else "photo"
            control[k].append((ex["sha"], score(view, ex["rgb"])))
    for k, n in zip(FULL, (36, 24), strict=True):
        if len(control[k]) != n or len({s for s, _ in control[k]}) != n:
            raise ValueError("Repeated or incomplete controls")
        table[k] = methods(control[k])
        # No account metadata on these sources. Avoid implying author counts.
        for record in table[k].values():
            record.pop("accountRate")
            record.pop("accounts")
    selection = rank(table)
    rotation = {}
    for k in COS:
        mode = rank(table, k)["chosen"]
        rotation[k] = {"chosen": mode, "heldOut": table[k][mode]}
    report = {
        "version": alert.VERSION,
        "enabled": False,
        "backend": "CPU",
        "input": inputs,
        "positiveSupport": pools,
        "method": METHOD,
        "tieOrder": list(alert.MODES),
        "development": table,
        "leaveOneCOSGroupOut": rotation,
        **selection,
    }
    source = path / "review-development.json"
    data.write(source, report)
    data.write(seal, {"report": digest(source), "choice": selection["chosen"]})
    print(selection, flush=True)


def gates(targets, controls):
    def sufficient(record, n, a):
        return record["matched"] >= n and record["accounts"] >= a

    def reliable(record):
        return record["scheduled"] > 0 and record["missing"] <= 0.05 * record["scheduled"]

    def rate(record, kind, predicate):
        return record[kind] is not None and bool(predicate(record[kind]))

    return {
        "targetSupport": sufficient(targets, 18, 15),
        "controlSupport": sufficient(controls, 45, 30),
        "targetCoverage": reliable(targets),
        "controlCoverage": reliable(controls),
        "frameSensitivity": rate(targets, "frameRate", lambda p: p >= 0.5),
        "accountSensitivity": rate(targets, "accountRate", lambda p: p >= 0.5),
        "frameFalseAlert": rate(controls, "frameRate", lambda p: p <= 0.15),
        "accountFalseAlert": rate(controls, "accountRate", lambda p: p <= 0.15),
    }


def frozen_choice(root):
    directory = root / "pyrois-lab" / DIR
    file = directory / "review-development.json"
    seal = data.read(directory / "freeze-review.json")
    report = data.read(file)
    if seal != {"report": digest(file), "choice": report["chosen"]} or report[
        "input"
    ] != provenance(root):
        raise ValueError("Thresholds or source changed")
    if report["chosen"] != rank(report["development"])["chosen"]:
        raise ValueError("Unexpected ranking")
    return seal


def confirm(root):
    directory = root / "pyrois-lab" / DIR
    dest = directory / "review-confirmation.json"
    if dest.exists():
        raise ValueError("Already evaluated")
    seal = frozen_choice(root)
    mode = seal["choice"]
    match = directory / "review-disjoint.json"
    overlap = data.read(match)
    if (
        overlap["plan"] != LOCK
        or overlap["script"] != digest(HERE / "pyrois_review_disjoint.py")
        or overlap["selectedPhotos"] != 136
        or overlap["accountOverlap"]
        or overlap["workOverlap"]
        or overlap["overlap"]["crossHits"]
        or overlap["overlap"]["withinHits"]
    ):
        raise ValueError("Cohort requires independent review")
    rows = defaultdict(list)
    accounts = [set(), set()]
    for ex in capture.marked(root):
        view = capture.load(capture.dest(root, ex), ex)
        key = ex["reference"]
        account = ex["author"]
        accounts[int(key > 0)].add(account)
        choices = score(view, ex["rgb"])
        result = choices[mode] if choices is not None else None
        hint = alert.reminder(ex["rgb"], view, experiment=alert.VERSION, mode=mode)
        if (hint is not None) != bool(result):
            raise ValueError("Inconsistent text alert")
        rows[LABELS[key]].append((account, result))
        if key:
            rows["positive"].append((account, result))
    if accounts[0] & accounts[1] or len(accounts[0]) != len(rows["negative"]):
        raise ValueError("Account conflict")
    outcomes = {k: metric(rows[k]) for k in ("positive", *LABELS)}
    gateset = gates(outcomes["positive"], outcomes["negative"])
    report = {
        "version": alert.VERSION,
        "enabled": False,
        "backend": "CPU",
        "seal": seal,
        "overlapCheck": digest(match),
        "outcomes": outcomes,
        "gateChecks": gateset,
        "promising": all(gateset.values()),
        "notes": "Prompt only. Account-disjoint enriched COS case-control cohort. Single unblinded-to-image Codex RGB screen before segmentation. No prevalence, pixel, depth or painting claims. Missing captures excluded from rate denominators. Frame-level Wilson intervals do not model labelling errors or common contributors.",
    }
    data.write(dest, report)
    print(mode, outcomes, report["gateChecks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["develop", "confirm"])
    args = parser.parse_args()
    (development if args.stage == "develop" else confirm)(args.root)
