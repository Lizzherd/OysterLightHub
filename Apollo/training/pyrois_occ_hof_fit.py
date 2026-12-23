"""Learn a separate hand-specific alert on distinct volunteers. Keep private."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pyrois_occ_fit as core
import pyrois_occ_model as model

HERE = Path(__file__).resolve().parent
EXPECTED = "11e08a5fb5837276ef8784e79b68280446025f22053b9a3277cabe754f32d745"
PLAN = HERE / "pyrois_occ_hof_plan.json"
CFG = core.read(PLAN)
VERSION = CFG["version"]
STAGES = {"develop": ("train", "validation"), "confirm": ("test",), "extension": ("extension",)}


def signature():
    if core.digest(PLAN) != EXPECTED:
        raise ValueError("Hand protocol changed")
    return {
        "plan": EXPECTED,
        "procedure": core.digest(Path(__file__)),
        "preprocess": core.digest(HERE / "pyrois_occ_hof_data.py"),
        "frozenFeatures": core.digest(Path(model.__file__)),
        "learning": core.digest(Path(core.__file__)),
    }


def manifest(work, phase):
    if phase not in STAGES:
        raise ValueError("Unknown stage")
    source = work / ("extension.json" if phase == "extension" else "pilot.json")
    data = core.read(source)
    proof = signature()
    if data["plan"] != proof["plan"] or data["script"] != proof["preprocess"]:
        raise ValueError("Unexpected split")
    if core.digest(work.parent / "development.json") != CFG["prior"]:
        raise ValueError("Broad alert changed")
    chosen = [r for r in data["rows"] if r["part"] in STAGES[phase]]
    available = {p: {r["person"] for r in data["rows"] if r["part"] == p} for p in data["split"]}
    if sum(map(len, available.values())) != len(set().union(*available.values())):
        raise ValueError("Volunteer shared across splits")
    return chosen, data["split"], core.digest(source)


def features(work, phase, backend):
    rows, split, fingerprint = manifest(work, phase)
    img = [r["sha"] for r in rows]
    if len(img) != len(set(img)) or not img:
        raise ValueError("Missing or repeated RGB")
    start = time.perf_counter()
    net = model.checked_model(work.parent, backend.device)
    x = np.empty((len(rows), 2, model.WIDTH), np.float32)
    for i in range(0, len(rows), 2):
        photos = [core.read_frame(work, r) for r in rows[i : i + 2]]
        x[i : i + len(photos)] = model.describe(net, photos, backend.device)
        if i % 300 == 0 or i == 2:
            backend.check()
            if i % 300 == 0:
                print(phase, i, "frozen embeddings", flush=True)
    backend.check()
    diff = None
    if backend.cuda:
        cpu = model.checked_model(work.parent, "cpu")
        diff = 0.0
        for idx in np.array_split(np.linspace(0, len(rows) - 1, 15, dtype=int), 5):
            other = model.describe(cpu, [core.read_frame(work, rows[i]) for i in idx], "cpu")
            diff = max(diff, float(abs(other - x[idx]).max()))
        if diff > 0.005:
            raise ValueError("Unexpected descriptor drift")
    report = {
        "input": fingerprint,
        "split": split,
        "device": backend.stats,
        "parityMaximum": diff,
        "parityRows": 15 if backend.cuda else 0,
        "extractionSeconds": round(time.perf_counter() - start, 3),
    }
    return rows, x, report


def masses(y, people):
    if y.ndim != 1 or y.shape != people.shape or set(y.tolist()) != {0, 1}:
        raise ValueError("Need both contact and non-contact frames")
    result = np.zeros(len(y))
    for cls in (0, 1):
        idx = y == cls
        present, inverse, n = np.unique(people[idx], return_inverse=True, return_counts=True)
        result[idx] = len(y) / (2 * len(present) * n[inverse])
    return result


def solve(x, y, people, device):
    import torch

    a = torch.from_numpy(x).to(device)
    w = torch.from_numpy(masses(y, people)[:, None]).to(device)
    t = torch.from_numpy((2.0 * y - 1.0)[:, None]).to(device)
    reg = torch.tensor(model.REG, dtype=a.dtype, device=device)
    rhs = (a.T @ (w * t)).repeat(1, len(model.REG))
    result = torch.zeros_like(rhs)
    r = rhs.clone()
    p = rhs.clone()
    n = (r * r).sum(0)
    for _ in range(core.RIDGE):
        q = a.T @ (w * (a @ p)) + reg * p
        delta = n / (q * p).sum(0).clamp(min=1e-30)
        result += p * delta
        r -= q * delta
        new = (r * r).sum(0)
        p = r + p * (new / n.clamp(min=1e-30))
        n = new
    remaining = rhs - a.T @ (w * (a @ result)) - reg * result
    residual = float((remaining.norm() / rhs.norm()).item())
    if not np.isfinite(residual) or residual > 1e-6:
        raise ValueError("Bad ridge solution")
    return result.cpu().numpy(), residual


def logits(x, weights):
    if weights["version"] != VERSION:
        raise ValueError("Unexpected hand version")
    raw = model.input_view(x, weights["scale"])
    z = model.normalized(raw, weights["mean"], weights["std"])
    w = weights["weight"]
    if w.shape != (raw.shape[1],) or not np.isfinite(w).all():
        raise ValueError("Invalid hand model")
    return z @ w


def rates(votes, people):
    if not len(votes):
        return {"frames": 0, "people": 0, "alerts": 0, "frameRate": None, "personRate": None}
    groups = np.unique(people)
    return {
        "frames": len(votes),
        "people": len(groups),
        "alerts": int(votes.sum()),
        "frameRate": float(votes.mean()),
        "personRate": float(np.mean([votes[people == k].mean() for k in groups])),
    }


def select(scores, y, people, legacy, medical):
    if not len(legacy) or not len(medical) or set(y.tolist()) != {0, 1}:
        raise ValueError("Missing validation group")
    all_scores = np.concatenate([scores, legacy, medical])
    thresholds = np.r_[np.unique(all_scores), np.nextafter(all_scores.max(), np.inf)]

    def sequence(v):
        return (len(v) - np.searchsorted(np.sort(v), thresholds, side="left")) / len(v)

    def balanced(label):
        ok = y == label
        return sequence(scores[ok]), np.mean(
            [sequence(scores[ok & (people == p)]) for p in np.unique(people[ok])], axis=0
        )

    plus, plus_person = balanced(1)
    minus, minus_person = balanced(0)
    extra = sequence(legacy)
    cover = sequence(medical)
    ok = (minus <= 0.1) & (minus_person <= 0.1) & (extra <= 0.1) & (cover <= 0.1)
    utility = (plus + plus_person) / 2
    cost = minus + minus_person + extra + cover
    j = max(np.flatnonzero(ok), key=lambda i: (utility[i], -cost[i]))
    threshold = float(thresholds[j])
    # If no detections are allowed, make silence explicit on every future frame.
    if utility[j] == 0:
        threshold = 1e15
    votes = scores >= threshold
    out = {
        "cutoff": threshold,
        "selection": float(utility[j]),
        "penalty": float(cost[j]),
        "oldControls": {"alerts": int((legacy >= threshold).sum()), "total": len(legacy)},
        "maskDistractors": {"alerts": int((medical >= threshold).sum()), "total": len(medical)},
    }
    for i, key in enumerate(("negative", "positive")):
        out[key] = rates(votes[y == i], people[y == i])
    return out


def train(work, gpu):
    lock = work / "hand-lock.json"
    if lock.exists():
        raise ValueError("Pilot already trained")
    device = core.Backend(gpu)
    rows, features_x, base = features(work, "develop", device)
    labels = np.array([r["label"] for r in rows])
    people = np.array([r["person"] for r in rows])
    train = np.array([r["part"] == "train" for r in rows])
    controls, old, _ = core.cached(work.parent, False)
    legacy = old[[r["part"] == "calibration" and r["label"] == 0 for r in controls]]
    medical = old[[r["part"] == "validation" and r["label"] == 3 for r in controls]]
    if len(legacy) != 102 or len(medical) != 131:
        raise ValueError("Changed validation distractors")
    start = time.perf_counter()
    trial = []
    parity = {}
    for scale in model.SCALES:
        raw = model.input_view(features_x[train], scale).astype(np.float64)
        mu = raw.mean(0)
        std = raw.std(0).clip(min=0.01)
        x = model.normalized(raw, mu, std)
        weights, residual = solve(x, labels[train], people[train], device.device)
        diff = None
        if device.cuda:
            check, _ = solve(x, labels[train], people[train], "cpu")
            diff = float(abs(check - weights).max())
            if diff > 1e-6:
                raise ValueError("Readout drift")
        parity[scale] = {"maxParameterDifferenceCPU": diff, "relativeResidual": residual}
        for j, reg in enumerate(model.REG):
            params = {
                "version": VERSION,
                "scale": scale,
                "mean": mu,
                "std": std,
                "weight": weights[:, j],
            }
            result = select(
                logits(features_x[~train], params),
                labels[~train],
                people[~train],
                logits(legacy, params),
                logits(medical, params),
            )
            params["cutoff"] = result["cutoff"]
            trial.append((f"{scale}/{reg}", result, params))
        device.check()
    best, score, params = max(trial, key=lambda r: (r[1]["selection"], -r[1]["penalty"]))
    candidate = work / "hand-readout.npz"
    np.savez(candidate, **params)
    record = {
        "version": VERSION,
        "enabled": False,
        "code": signature(),
        "extraction": base,
        "parity": parity,
        "fittingSeconds": round(time.perf_counter() - start, 3),
        "trainingInputs": int(train.sum()),
        "contextPixels": 192,
        "iterations": core.RIDGE,
        "selected": best,
        "candidates": {k: v for k, v, _ in trial},
        "head": core.sha(candidate),
    }
    out = work / "hand-development.json"
    core.write(out, record)
    core.write(
        lock,
        {
            "version": VERSION,
            "head": record["head"],
            "candidate": best,
            "development": core.digest(out),
        },
    )
    print(best, score, parity, device.stats, flush=True)


def locked(work):
    dev = core.read(work / "hand-development.json")
    lock = core.read(work / "hand-lock.json")
    path = work / "hand-readout.npz"
    if (
        lock
        != {
            "version": VERSION,
            "head": core.sha(path),
            "candidate": dev["selected"],
            "development": core.digest(work / "hand-development.json"),
        }
        or lock["head"] != dev["head"]
        or dev["code"] != signature()
        or dev["enabled"]
        or core.digest(work / "pilot.json") != dev["extraction"]["input"]
    ):
        raise ValueError("Changed pilot")
    with np.load(path, allow_pickle=False) as z:
        fit = {k: v.item() if not v.ndim else v for k, v in z.items()}
    if fit["cutoff"] != dev["candidates"][dev["selected"]]["cutoff"]:
        raise ValueError("Changed selection")
    return lock, fit


def describe(votes, y, people):
    result = {}
    for i, k in enumerate(("negative", "positive")):
        result[k] = rates(votes[y == i], people[y == i])
    return result


def gates(group):
    a, b = group["positive"], group["negative"]
    return {
        "positiveSupport": a["frames"] >= 35 and a["people"] >= 4,
        "negativeSupport": b["frames"] >= 35 and b["people"] >= 4,
        "frameSensitivity": a["frameRate"] is not None and a["frameRate"] >= 0.5,
        "personSensitivity": a["personRate"] is not None and a["personRate"] >= 0.5,
        "frameFalseRate": b["frameRate"] is not None and b["frameRate"] <= 0.15,
        "personFalseRate": b["personRate"] is not None and b["personRate"] <= 0.15,
    }


def confirm(work, phase, gpu):
    path = work / ("hand-" + phase + ".json")
    if phase not in ("confirm", "extension") or path.exists():
        raise ValueError("Expected unopened test")
    lock, head = locked(work)
    prior, broad = core.sealed(work.parent)
    device = core.Backend(gpu)
    rows, x, summary = features(work, phase, device)
    y = np.array([r["label"] for r in rows])
    ids = np.array([r["person"] for r in rows])
    new = logits(x, head) >= head["cutoff"]
    old = model.decision(x, broad)
    stats = describe(new, y, ids)
    guard = gates(stats)
    report = {
        "version": VERSION,
        "enabled": False,
        "stage": phase,
        "code": signature(),
        "lock": lock,
        "previous": prior,
        "features": summary,
        "priorAlert": describe(old, y, ids),
        "handAlert": stats,
        "checks": guard,
        "promising": all(guard.values()),
        "scope": "Lab recordings with manually drawn hand masks and a projected facial ellipse. Repeated frames within each participant are not independent. Neither this population nor the annotation policy is interchangeable with COS photos. No combined decision.",
    }
    core.write(path, report)
    print("prior", report["priorAlert"], "hand", stats, guard, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("phase", choices=tuple(STAGES))
    args.add_argument("--cpu", action="store_true")
    options = args.parse_args()
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    folder = options.root / "pyrois-lab" / core.DIR / "vlm"
    if options.phase == "develop":
        train(folder, not options.cpu)
    else:
        confirm(folder, options.phase, not options.cpu)
