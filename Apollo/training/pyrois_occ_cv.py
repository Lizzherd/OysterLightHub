"""Internal nested hand-alert validation. No scoring of the held HOF groups.

Every outer decision uses a readout and threshold selected without this
volunteer's frames. Previously opened development controls can constrain
thresholds but are never counted as additional hand-labelled observations.
"""

import argparse
import hashlib
import os
import time
from collections import Counter
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
import pyrois_occ_hof_fit as hand
from pyrois_occ_hof_fit import core, model

HERE = Path(__file__).resolve().parent
PLAN = HERE / "pyrois_occ_cv_plan.json"
LOCK = "317b617f138507a8149d6272927861e65d46a2cc252bbd17bcef9c24d60ff94a"
CFG = core.read(PLAN)
VERSION = CFG["version"]
SCHEDULE = ("pooled", "conservative")


def design():
    proof = hand.signature()
    if (
        core.digest(PLAN) != LOCK
        or CFG["enabled"]
        or CFG["base"] != proof["plan"]
        or CFG["fitVersion"] != proof["procedure"]
    ):
        raise ValueError("Unexpected protocol")
    return {"plan": LOCK, "code": core.digest(Path(__file__)), "base": proof}


def groups(y, people):
    if y.shape != people.shape or y.ndim != 1 or set(y.tolist()) != {0, 1}:
        raise ValueError("Bad participant arrays")
    all_users = np.unique(people)
    controls = set(people[y == 0])

    def order(p):
        raw = (CFG["seed"] + "/" + str(int(p))).encode("ascii")
        return p not in controls, hashlib.sha256(raw).digest()

    mapping = {p: i % 5 for i, p in enumerate(sorted(all_users, key=order))}
    tags = np.array([mapping[p] for p in people])
    if len(mapping) != 15 or len(controls) != 12 or set(people[y == 1]) != set(mapping):
        raise ValueError("Expected the original development participants")
    for g in range(5):
        if len(set(people[(y == 0) & (tags == g)])) < 2 or len(set(people[tags == g])) != 3:
            raise ValueError("Unusable group")
    return tags


def regress(x, y, people, reg):
    """Exact sample-space weighted ridge with a feature-space residual check."""
    mass = hand.masses(y, people)
    root = np.sqrt(mass)
    xw = x * root[:, None]
    z = (2.0 * y - 1.0) * root
    gram = xw @ xw.T
    rhs = xw.T @ z
    if not np.linalg.norm(rhs) > 0:
        raise ValueError("Degenerate training data")
    for ridge in reg:
        if not ridge > 0:
            raise ValueError("Non-positive ridge")
        kernel = gram.copy()
        kernel.flat[:: len(gram) + 1] += ridge
        coeff = xw.T @ np.linalg.solve(kernel, z)
        err = (xw.T @ (xw @ coeff) + ridge * coeff) - rhs
        residual = float(np.linalg.norm(err) / np.linalg.norm(rhs))
        if not np.isfinite(residual) or residual > 1e-8:
            raise ValueError("Unstable readout")
        yield coeff, residual


def candidates(x, y, people):
    for scale in model.SCALES:
        data = model.input_view(x, scale).astype(np.float64)
        mu = data.mean(0)
        std = data.std(0).clip(min=0.01)
        z = model.normalized(data, mu, std)
        outputs = regress(z, y, people, model.REG)
        for ridge, (weight, err) in zip(model.REG, outputs, strict=True):
            yield (
                f"{scale}/{ridge}",
                {"mean": mu, "std": std, "weight": weight, "scale": scale, "version": VERSION},
                err,
            )


def score(x, head):
    if head["version"] != VERSION:
        raise ValueError("Wrong study")
    data = model.input_view(x, head["scale"])
    return model.normalized(data, head["mean"], head["std"]) @ head["weight"]


def calibrate(scores, y, people, tags, legacy, medical):
    if not len(legacy) or not len(medical) or any(len(s) != len(scores) for s in [y, people, tags]):
        raise ValueError("Missing calibration evidence")
    if not np.isfinite(np.r_[scores, legacy, medical]).all():
        raise ValueError("Invalid score")
    thresholds = np.r_[np.unique(np.r_[scores, legacy, medical]), np.inf]

    def curve(x):
        if not len(x):
            raise ValueError("Empty development group")
        return (len(x) - np.searchsorted(np.sort(x), thresholds, side="left")) / len(x)

    def rates(mask):
        frame = curve(scores[mask])
        person = np.mean(
            [curve(scores[mask & (people == p)]) for p in np.unique(people[mask])], axis=0
        )
        return frame, person

    positive = rates(y == 1)
    negative = rates(y == 0)
    cos = curve(legacy)
    medical_rate = curve(medical)
    valid = (negative[0] <= 0.1) & (negative[1] <= 0.1) & (cos <= 0.1) & (medical_rate <= 0.1)
    objective = (positive[0] + positive[1]) / 2
    cost = negative[0] + negative[1] + cos + medical_rate
    strict = valid.copy()
    for g in np.unique(tags):
        f, v = rates((y == 0) & (tags == g))
        strict &= (f <= 0.15) & (v <= 0.15)

    def choose(allowed):
        j = max(np.flatnonzero(allowed), key=lambda i: (objective[i], -cost[i]))
        cutoff = 1e15 if objective[j] == 0 else float(thresholds[j])
        return {"cutoff": cutoff, "utility": float(objective[j]), "cost": float(cost[j])}

    return {"pooled": choose(valid), "conservative": choose(strict)}


def choose(x, y, users, tag, legacy, medical):
    """All arrays here contain only the outer training subset."""
    maximum = 0.0
    held = {}
    seen = np.zeros(len(y), bool)
    for i in np.unique(tag):
        valid = tag == i
        fit = ~valid
        if np.any(seen & valid) or set(users[valid]) & set(users[fit]):
            raise ValueError("Shared volunteer")
        seen |= valid
        for key, candidate, err in candidates(x[fit], y[fit], users[fit]):
            maximum = max(maximum, err)
            held.setdefault(key, np.full(len(y), np.nan))[valid] = score(x[valid], candidate)
    if not seen.all():
        raise ValueError("Missing predictions")
    options = {name: [] for name in SCHEDULE}
    for key, candidate, err in candidates(x, y, users):
        maximum = max(maximum, err)
        tuned = calibrate(
            held[key], y, users, tag, score(legacy, candidate), score(medical, candidate)
        )
        for name, result in tuned.items():
            options[name].append((key, result, {**candidate, "cutoff": result["cutoff"]}))
    selection = {}
    for name, results in options.items():
        if len(results) != 9:
            raise ValueError("Expected the nine planned alternatives")
        selection[name] = max(results, key=lambda r: (r[1]["utility"], -r[1]["cost"]))
    return selection, maximum


def outer(x, y, users, tags, legacy, medical):
    if any(len(np.unique(tags[users == u])) != 1 for u in np.unique(users)):
        raise ValueError("Shared volunteer in evaluation")
    guess = {k: np.zeros(len(y), bool) for k in SCHEDULE}
    choices = {k: Counter() for k in SCHEDULE}
    passed = Counter()
    observed = np.zeros(len(y), bool)
    maximum = 0.0
    for g in range(5):
        held = tags == g
        fit = ~held
        if observed[held].any() or not held.any():
            raise ValueError("Bad evaluation fold")
        observed |= held
        # Obtain all selections before opening either set of predictions.
        heads, err = choose(x[fit], y[fit], users[fit], tags[fit], legacy, medical)
        maximum = max(maximum, err)
        for name, (label, _, head) in heads.items():
            choices[name][label] += 1
            result = score(x[held], head) >= head["cutoff"]
            guess[name][held] = result
            local = hand.gates(hand.describe(result, y[held], users[held]))
            passed[name] += int(all(t for k, t in local.items() if not k.endswith("Support")))
        print("Outer folds finished", g + 1, flush=True)
    if not observed.all():
        raise ValueError("Unassigned data")
    report = {}
    for name, alert in guess.items():
        verdict = hand.describe(alert, y, users)
        report[name] = {
            "choices": dict(choices[name]),
            "foldsWithinRateBounds": passed[name],
            "results": verdict,
            "checks": hand.gates(verdict),
        }
    return report, maximum


def run(work):
    proof = design()
    out = work / "hand-cv.json"
    head = work / "hand-cv.npz"
    if out.exists() or head.exists():
        raise ValueError("Development study already recorded")
    if core.digest(work / "pilot.json") != CFG["pilot"]:
        raise ValueError("Unexpected development source")
    # Only the prior training and validation views are decoded.
    rows, x, summary = hand.features(work, "develop", core.Backend(False))
    if len(rows) != 849 or {r["part"] for r in rows} != {"train", "validation"}:
        raise ValueError("Unexpected source")
    people = np.array([r["person"] for r in rows])
    y = np.array([r["label"] for r in rows])
    tags = groups(y, people)
    control, previous, _ = core.cached(work.parent, False)
    legacy = previous[[r["part"] == "calibration" and r["label"] == 0 for r in control]]
    medical = previous[[r["part"] == "validation" and r["label"] == 3 for r in control]]
    if len(legacy) != 102 or len(medical) != 131:
        raise ValueError("Recheck controls")
    start = time.perf_counter()
    report, worst = outer(x, y, people, tags, legacy, medical)
    final, err = choose(x, y, people, tags, legacy, medical)
    label, selection, params = final["conservative"]
    np.savez(head, **params)
    record = {
        "version": VERSION,
        "enabled": False,
        "developmentOnly": True,
        "source": proof,
        "device": summary["device"],
        "numpy": np.__version__,
        "featureSeconds": summary["extractionSeconds"],
        "fitSeconds": round(time.perf_counter() - start, 3),
        "maximumRelativeResidual": max(worst, err),
        "development": {
            "frames": len(y),
            "participants": len(set(people)),
            "positive": int(y.sum()),
            "negative": int((y == 0).sum()),
            "negativeParticipants": len(set(people[y == 0])),
            "oldCOSControls": len(legacy),
            "medicalDistractors": len(medical),
        },
        "outer": report,
        "privateCandidate": {
            "scheme": "conservative",
            "choice": label,
            "cutoff": selection["cutoff"],
            "head": core.sha(head),
            "evaluatedOnFreshData": False,
        },
        "scope": "Planned after the hand.dev.5 primary result. This is an exploratory study on the original development volunteers. No fresh test of the final combined head, no product use and no application to any held participant.",
    }
    core.write(out, record)
    print(report, "max residual", max(worst, err), "primary", label, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root / "pyrois-lab" / core.DIR / "vlm")
