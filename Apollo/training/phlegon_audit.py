"""Independent Phlegon calibration sensitivity and one-building-out checks.

Run train_phlegon.py --check first. This diagnostic uses the same fixed data
index and row order. It never modifies the adapter, thresholds or predictions.
Torch handles double-precision loss and gradient, SciPy drives L-BFGS-B.
"""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import train_phlegon as fit
from scipy.optimize import minimize
from scipy.special import expit
from train_phlegon import MATERIAL_KEYS, check, encode, ph

# Reviewed source palette IDs -> one-based DMS46 IDs.
EXPECTED = {
    3: 4,
    4: 7,
    5: 10,
    6: 11,
    7: 35,
    8: 13,
    9: 15,
    10: 16,
    11: 17,
    12: 19,
    13: 37,
    15: 22,
    17: 23,
    18: 24,
    20: 25,
    21: 26,
    22: 28,
    23: 29,
    24: 30,
    27: 38,
    29: 39,
    30: 41,
    31: 43,
    32: 44,
    33: 36,
    34: 8,
    35: 5,
    36: 3,
    38: 40,
}


def objective_fit(torch, device, p, correct):
    # Independent optimizer and autodiff. Only the two parameters and their
    # gradients cross the accelerator boundary during each optimizer step.
    z = torch.as_tensor(p, device=device, dtype=torch.float64).clamp(1.0e-6, 1 - 1.0e-6).logit()
    y = torch.as_tensor(correct, device=device, dtype=torch.float64)

    def objective(coef):
        theta = torch.tensor(coef, device=device, dtype=torch.float64, requires_grad=True)
        logits = theta[0] * z + theta[1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="sum")
        loss += 64 * ((theta[0] - 1) ** 2 + theta[1] ** 2)
        loss = loss / y.numel()
        (grad,) = torch.autograd.grad(loss, (theta,))
        return float(loss.detach()), grad.detach().cpu().numpy()

    result = minimize(
        objective,
        [1.0, 0.0],
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.05, 3.0), (-5.0, 5.0)],
        options=dict(ftol=1e-14, gtol=1e-9, maxiter=120, maxls=80),
    )
    check(np.isfinite(result.x).all() and result.success, f"Independent optimizer failed {result}")
    return result.x


def accepted(ids, p):
    return (ids != 9) & (p >= 0.35)


def apply(p, coeffs):
    a, b = coeffs
    raw = p.astype(float).clip(1e-6, 1.0 - 1e-6)
    return expit(np.log(raw / (1 - raw)) * a + b)


def quality(p, q, y):
    u, v = (float(np.mean((r.astype(float) - y) ** 2)) for r in (p, q))
    return dict(pixels=len(y), accuracy=float(y.mean()), rawBrier=u, newBrier=v, relativeGain=1 - v / u)


def refit(data, torch, device, adapter):
    ids, p, right, scene, blocks = data
    keep = accepted(ids, p)
    buildings = sorted(set(blocks))
    weights = {r["id"]: (r["slope"], r["intercept"]) for r in adapter["classes"]}
    dropped = {str(b): [] for b in buildings}
    learned = {}
    differences = []
    predictions = p.copy()
    for k in range(1, 47):
        if k in (9, 20, 32):
            continue
        loc = np.flatnonzero(keep & (ids == k))
        if len(loc) < 4096:
            continue
        sample_scenes = scene[loc]
        responds = right[loc]
        sample_buildings = blocks[sample_scenes]
        for held in [None, *buildings]:
            train = np.ones(len(loc), bool) if held is None else sample_buildings != held
            answer = responds[train]
            scenes = np.unique(sample_scenes[train])
            if (
                len(answer) < 4096
                or answer.sum() < 128
                or (~answer).sum() < 128
                or len(scenes) < 20
                or len(np.unique(blocks[scenes])) < 3
            ):
                if held is None:
                    break
                dropped[str(held)].append(MATERIAL_KEYS[k])
                continue
            solution = objective_fit(torch, device, p[loc[train]], answer)
            if held is None:
                learned[k] = solution
                check(k in weights, "Unexpected class in independent fit")
                differences.append(np.max(abs(apply(p[loc], solution) - apply(p[loc], weights[k]))))
            else:
                test = loc[~train]
                predictions[test] = apply(p[test], solution)
    check(set(learned) == set(weights), "Fitted class mismatch")
    error = max(float(np.max(abs(learned[k] - weights[k]))) for k in learned)
    check(error < 1.0e-4 and max(differences) < 1.0e-4, "Independent fit mismatch")
    result = dict(
        eligibleClasses=len(learned),
        maxAbsCoefficientGap=error,
        maxAbsScoreGap=float(max(differences)),
        allHeldOut=quality(p[keep], predictions[keep], right[keep]),
        buildings={},
    )
    for b in buildings:
        m = keep & (blocks == b)[scene]
        result["buildings"][str(b)] = {
            **quality(p[m], predictions[m], right[m]),
            "classesDropped": dropped[str(b)],
            "scenes": int((blocks == b).sum()),
        }
    return result


def ranking(p, q, y, threshold):
    candidate = q >= threshold
    base = p >= threshold
    n = int(candidate.sum())
    # Stable tie-breaking matches validation order.
    old_top = np.argsort(-p, kind="stable")[:n]
    return dict(
        rawPixels=int(base.sum()),
        newPixels=n,
        rawAccuracy=float(y[base].mean()),
        newAccuracy=float(y[candidate].mean()),
        rawCoverage=float(base.mean()),
        newCoverage=float(candidate.mean()),
        rawTopNAccuracy=float(y[old_top].mean()),
        lostCorrect=int((base & ~candidate & y).sum()),
        lostWrong=int((base & ~candidate & ~y).sum()),
        gainedCorrect=int((~base & candidate & y).sum()),
        gainedWrong=int((~base & candidate & ~y).sum()),
    )


def ece(p, y, n):
    p = p.astype(float)
    edges = np.arange(1, n, dtype=float) / n
    group = np.searchsorted(edges, p, side="right")
    return float(np.abs(np.bincount(group, weights=p - y)).sum() / len(p))


def sensitivity(data, reference):
    ids, p, right, scenes, buildings = data
    keep = accepted(ids, p)
    gated = np.where(keep, ids, 0).astype(np.uint8)
    q = ph.calibrate(gated, p)
    check(np.array_equal(p[~keep], q[~keep]), "Protected score changed")
    p, q, y, k, s = (a[keep] for a in (p, q, right, ids, scenes))
    row = quality(p, q, y)
    row["thresholds"] = {
        f"{threshold:.2f}": ranking(p, q, y, threshold)
        for threshold in (0.35, 0.43, 0.57, 0.61, 0.70, 0.80, 0.90)
    }
    row["ece"] = {str(n): dict(raw=ece(p, y, n), new=ece(q, y, n)) for n in (5, 10, 15, 30, 60)}
    row["material"] = {}
    for key, expected in reference["classes"].items():
        m = k == MATERIAL_KEYS.index(key)
        measured = quality(p[m], q[m], y[m])
        check(
            abs(measured["relativeGain"] - expected["relativeBrierGain"]) < 1.0e-10,
            "Per-material Brier discrepancy",
        )
        row["material"][key] = {
            **measured,
            "scenes": len(np.unique(s[m])),
            "rawMean": float(p[m].astype(float).mean()),
            "newMean": float(q[m].astype(float).mean()),
        }
    check(
        abs(row["relativeGain"] - reference["accepted"]["relativeBrierGain"]) < 1.0e-10,
        "Aggregate Brier discrepancy",
    )
    for key, channel in [("raw", "baseline"), ("new", "candidate")]:
        check(
            abs(row["ece"]["15"][key] - reference["accepted"][channel]["ece"]) < 1.0e-10,
            "ECE discrepancy",
        )
    sceneDelta = np.bincount(s, weights=(p.astype(float) - y) ** 2 - (q.astype(float) - y) ** 2)
    changed = np.unique(s)
    row["scenes"] = len(changed)
    row["improvedScenes"] = int((sceneDelta[changed] > 0).sum())
    row["regressedScenes"] = int((sceneDelta[changed] < 0).sum())
    row["buildings"] = len(np.unique(buildings))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    args.job.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(fit.HERE.parent))
    import apollo_compute
    import torch

    torch.set_num_threads(2)
    if args.device == "cuda":
        check(torch.cuda.is_available(), "Use an available CUDA runtime")
    reference = json.loads((fit.HERE / "phlegon-validation.json").read_text("utf8"))
    candidate = ph.ASSET.read_bytes()
    sha = sha256(candidate).hexdigest()
    check(reference["candidateSha256"] == sha and ph.available(), "Unexpected adapter")
    check(
        {i: int(v + 1) for i, v in enumerate(fit.MAPPING) if v != 255} == EXPECTED,
        "Check material palette mapping",
    )
    cache = args.root / "dms-pixels"
    index = fit.describe_index(cache, args.root / "realIllumination")
    check(index[2] == reference["audit"], "Different data from release")
    print("Replayed", index[2]["scenes"], "MIT scenes", flush=True)
    report = dict(
        format="OysterLightLab/Apollo/PhlegonSensitivity/1",
        scope="Post hoc, no deployment decisions",
        mappedClasses=len(EXPECTED),
        adapterSha256=sha,
        torch=str(torch.__version__),
        device=args.device,
        apolloRuntime=apollo_compute.ACTIVE,
    )
    if args.device == "cuda":
        report["deviceName"] = torch.cuda.get_device_name()
    report["refit"] = refit(
        fit.load_split(cache, index, "train"), torch, args.device, json.loads(candidate)
    )
    print("Solver max coefficient gap", report["refit"]["maxAbsCoefficientGap"], flush=True)
    for split in ("validation", "test"):
        row = sensitivity(fit.load_split(cache, index, split), reference[split])
        report[split] = row
        print(split, row["pixels"], "Brier delta", row["relativeGain"], "ECE", row["ece"]["15"])
    (args.job / "phlegon_audit.json").write_bytes(encode(report))


if __name__ == "__main__":
    main()
