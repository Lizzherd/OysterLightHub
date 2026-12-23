"""Frozen image features and bounded local CPU/CUDA readout training.

No photography data, embeddings, fitted parameters or identifiers are
included in the released reports. No fitting on any held-out source.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
import pyrois_occ_model as model

HERE = Path(__file__).resolve().parent
DIR = "occlusion-learning-4"
PLAN = "6d9e785e88834b5bca4471baf753198bb3129ec9af4ce792066a9294fe072bdd"
GROUPS = "6411381f9ce8932ca69fd85b212d0617f2e9bc4214a7e569bb5a43946db39b2c"
DEV = ("train", "validation", "calibration")
TEST = ("provider_test", "mask", "cos")
RIDGE = 144
MIB = 1024**2
CAP = 150
CHOICE = (
    "Fit one binary and two subtype outputs with class-balanced ridge regression. "
    "Use validation blocked and mask rates and previous COS development recall with equal weight. "
    "Require <=10 percent validation and previous COS control alerts separately. "
    "Break ties by lower summed false rates then listed candidate and ascending threshold. "
    "A silent choice is always available."
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(
        (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf8")
    )
    tmp.replace(path)


def code():
    names = ["plan.json", "cos.py", "baseline.py", "data.py", "model.py", "fit.py"]
    return {"pyrois_occ_" + name: digest(HERE / ("pyrois_occ_" + name)) for name in names}


def dataset(work):
    plan = HERE / "pyrois_occ_plan.json"
    if (
        digest(plan) != PLAN
        or read(plan)["version"] != model.VERSION
        or read(plan)["data"]["weight"] != model.WEIGHT
        or digest(work / "groups.json") != GROUPS
    ):
        raise ValueError("Different split or version")
    row = read(work / "groups.json")
    if row["header"]["input"]["code"] != digest(HERE / "pyrois_occ_data.py"):
        raise ValueError("Different group code")
    if {r["part"] for r in row["rows"]} != set(DEV + TEST):
        raise ValueError("Missing cohorts")
    return row


def free_mib():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=6,
        )
        return int(result.stdout.splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError, IndexError):
        return 0


class Backend:
    def __init__(self, prefer):
        import torch
        import torchvision

        cv.setNumThreads(1)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(138)
        self.initial = free_mib() if prefer else 0
        self.cuda = bool(self.initial > 3072 and torch.cuda.is_available())
        self.device = "cuda:0" if self.cuda else "cpu"
        self.stats = {
            "device": self.device,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "opencv": cv.__version__,
            "cudaInitialFreeMiB": self.initial,
            "tensorCapMiB": CAP,
            "peakAllocatedMiB": 0,
            "peakReservedMiB": 0,
            "sampledTotalChangeMiB": 0,
        }
        if self.cuda:
            torch.cuda.set_per_process_memory_fraction(
                CAP * MIB / torch.cuda.get_device_properties(0).total_memory, 0
            )
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            self.stats["hardware"] = torch.cuda.get_device_name(0)
            self.check()

    def check(self):
        if not self.cuda:
            return
        import torch

        torch.cuda.synchronize()
        avail = free_mib()
        delta = self.initial - avail
        self.stats["peakAllocatedMiB"] = round(torch.cuda.max_memory_allocated() / MIB, 3)
        self.stats["peakReservedMiB"] = round(torch.cuda.max_memory_reserved() / MIB, 3)
        self.stats["sampledTotalChangeMiB"] = max(self.stats["sampledTotalChangeMiB"], delta)
        if avail < 2048 or delta > 875 or self.stats["peakReservedMiB"] > CAP:
            raise MemoryError("Stop the CUDA process and retry on CPU")


def read_frame(work, row):
    path = (work / row["file"]).resolve()
    if not path.is_relative_to(work.resolve()) or sha(path) != row["digest"]:
        raise ValueError("Image cache changed")
    return cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)[:, :, ::-1]


def extract(work, gpu, held):
    dataset_info = dataset(work)
    label = "test" if held else "dev"
    if held:
        sealed(work)
    path = work / (label + "-features.npz")
    meta = work / (label + "-features.json")
    if meta.exists():
        raise ValueError("Features already sealed")
    rows = [r for r in dataset_info["rows"] if r["part"] in (TEST if held else DEV)]
    backend = Backend(gpu)
    start = time.perf_counter()
    net = model.checked_model(work, backend.device)
    features = np.empty((len(rows), 2, model.WIDTH), np.float32)
    backend.check()
    count = 2 if backend.cuda else 3
    for n in range(0, len(rows), count):
        rgb = [read_frame(work, row) for row in rows[n : n + count]]
        features[n : n + len(rgb)] = model.describe(net, rgb, backend.device)
        if n in [0, count, 10 * count] or n % 240 == 0:
            backend.check()
            if n % 240 == 0:
                print(label, n, backend.stats, flush=True)
    backend.check()
    delta = 0.0
    if backend.cuda:
        # Only the development split contributes to model selection.
        cpu = model.checked_model(work, "cpu")
        indexes = np.linspace(0, len(rows) - 1, 18, dtype=int)
        for k in range(0, len(indexes), 3):
            chosen = indexes[k : k + 3]
            check = model.describe(cpu, [read_frame(work, rows[i]) for i in chosen], "cpu")
            delta = max(delta, float(abs(check - features[chosen]).max()))
        if delta > 0.005:
            raise ValueError("Device disagreement")
    if not np.isfinite(features).all():
        raise ValueError("Invalid features")
    np.savez(path, features=features)
    report = {
        "plan": PLAN,
        "groups": GROUPS,
        "source": code(),
        "weight": model.WEIGHT,
        "cache": sha(path),
        "rows": len(rows),
        "timingSeconds": round(time.perf_counter() - start, 3),
        "backend": backend.stats,
        "parityFrames": 18 if backend.cuda else 0,
        "maxDescriptorDifference": delta if backend.cuda else None,
    }
    write(meta, report)
    print(
        label,
        "features",
        report["rows"],
        report["backend"],
        report["maxDescriptorDifference"],
        flush=True,
    )


def cached(work, held):
    info = dataset(work)
    label = "test" if held else "dev"
    path = work / (label + "-features.npz")
    meta = read(work / (label + "-features.json"))
    rows = [r for r in info["rows"] if r["part"] in (TEST if held else DEV)]
    if (
        meta["groups"] != GROUPS
        or meta["source"] != code()
        or meta["cache"] != sha(path)
        or meta["rows"] != len(rows)
    ):
        raise ValueError("Wrong feature array")
    with np.load(path, allow_pickle=False) as f:
        features = f["features"]
    if features.shape != (len(rows), 2, model.WIDTH):
        raise ValueError("Feature count")
    return rows, features, meta


def targets(labels):
    y = np.asarray(labels)
    if y.ndim != 1 or set(y.tolist()) != {0, 1, 2, 3}:
        raise ValueError("Need all annotations")
    counts = np.bincount(y)
    weights = len(y) / (4 * counts[y])
    response = np.column_stack(
        [np.where(y >= 2, 1.0, -1.0), np.where(y == 2, 1.0, -1 / 3), np.where(y == 3, 1.0, -1 / 3)]
    )
    return weights, response


def regress(x, y, device):
    """Batched conjugate gradients for nine columns without a primal Gram matrix."""
    import torch

    weight, signs = targets(y)
    x = torch.from_numpy(x).to(device)
    w = torch.from_numpy(weight[:, None]).to(device)
    t = torch.from_numpy(signs).to(device)
    ridge = torch.tensor(model.REG, dtype=x.dtype, device=device).repeat_interleave(3)
    rhs = (x.T @ (w * t)).repeat(1, len(model.REG))
    coef = torch.zeros_like(rhs)
    r = rhs.clone()
    p = rhs.clone()
    norm = (r * r).sum(0)
    initial = norm.clone()
    for _ in range(RIDGE):
        a = x.T @ (w * (x @ p)) + ridge * p
        step = norm / (p * a).sum(0).clamp(min=1e-30)
        coef += p * step
        r -= a * step
        new = (r * r).sum(0)
        p = r + p * (new / norm.clamp(min=1e-30))
        norm = new
    residual = rhs - x.T @ (w * (x @ coef)) - ridge * coef
    error = float(torch.sqrt((residual * residual).sum(0) / initial.clamp(min=1e-30)).max().item())
    if not np.isfinite(error) or error > 1e-6:
        raise ValueError("Linear solve failed")
    return coef.cpu().numpy(), error


def threshold(scores, field):
    valid = field == "validation"
    prior = field == "calibration"
    if (
        len(scores) != len(field)
        or not np.isfinite(scores).all()
        or not valid.any()
        or not prior.any()
    ):
        raise ValueError("Missing validation outputs")
    return np.concatenate([np.unique(scores), [np.nextafter(np.float64(scores.max()), np.inf)]])


def choose(scores, field, y):
    step = threshold(scores, field)
    vp = field == "validation"
    cp = field == "calibration"
    pools = (vp & (y == 2), vp & (y == 3), cp & (y != 0), vp & (y < 2), cp & (y == 0))
    if any(not p.any() for p in pools):
        raise ValueError("Unsupported selection cohort")
    rates = []
    for group in pools:
        n = int(group.sum())
        rates.append((n - np.searchsorted(np.sort(scores[group]), step, side="left")) / n)
    valid = (rates[3] <= 0.1) & (rates[4] <= 0.1)
    if not valid.any():
        raise ValueError("Missing silent fallback")
    recall = (rates[0] + rates[1] + rates[2]) / 3
    false = rates[3] + rates[4]
    best = max(np.flatnonzero(valid), key=lambda i: (recall[i], -false[i]))
    return {
        "cutoff": float(step[best]),
        "selection": float(recall[best]),
        "penalty": float(false[best]),
        "gates": [
            {"total": int(p.sum()), "alerts": int(np.sum(scores[p] >= step[best]))} for p in pools
        ],
    }


def trial(x, y, field, scale, device):
    raw = model.input_view(x, scale)
    fit = field == "train"
    sample = raw[fit].astype(np.float64)
    center = sample.mean(0)
    std = sample.std(0).clip(min=0.01)
    inp = model.normalized(sample, center, std)
    weights, residual = regress(inp, y[fit], device)
    drift = None
    if device != "cpu":
        control, _ = regress(inp, y[fit], "cpu")
        drift = float(abs(control - weights).max())
        if drift > 1e-6:
            raise ValueError("Readout differs on CPU")
    candidates = []
    for i, reg in enumerate(model.REG):
        for kind in model.SCORES:
            fitted = {
                "version": model.VERSION,
                "scale": scale,
                "weight": weights[:, 3 * i : 3 * i + 3],
                "mean": center,
                "std": std,
                "kind": kind,
            }
            output = model.apply(x[~fit], fitted)
            record = choose(output, field[~fit], y[~fit])
            key = f"{scale}/{kind}/{reg}"
            fitted["cutoff"] = record["cutoff"]
            candidates.append((key, record, fitted))
    return candidates, residual, drift


def learn(work, gpu):
    if (work / "lock.json").exists():
        raise ValueError("Selection already sealed")
    rows, features, meta = cached(work, False)
    field = np.array([r["part"] for r in rows])
    labels = np.array([r["label"] for r in rows])
    if set(field) != set(DEV):
        raise ValueError("Unexpected labels")
    engine = Backend(gpu)
    start = time.perf_counter()
    all_trials = []
    drift = {}
    for scale in model.SCALES:
        result, residual, delta = trial(features, labels, field, scale, engine.device)
        engine.check()
        all_trials.extend(result)
        drift[scale] = {"residual": residual, "maxParameterDifferenceCPU": delta}
    key, best, fit = max(all_trials, key=lambda v: (v[1]["selection"], -v[1]["penalty"]))
    if not best["selection"] > 0.0:
        fit["cutoff"] = np.float64(1e15)
        best["cutoff"] = float(fit["cutoff"])
    path = work / "readout.npz"
    np.savez(path, **fit)
    elapsed = time.perf_counter() - start
    record = {
        "version": model.VERSION,
        "enabled": False,
        "method": CHOICE,
        "source": code(),
        "features": meta,
        "backend": engine.stats,
        "iterations": RIDGE,
        "parity": drift,
        "cohorts": dataset(work)["header"],
        "poolOrder": [
            "validationBlocked",
            "validationMask",
            "priorCOSPositive",
            "validationNegative",
            "priorCOSNegative",
        ],
        "trainingClasses": dict(Counter(map(str, labels[field == "train"]))),
        "fitSeconds": round(elapsed, 3),
        "candidates": {k: v for k, v, _ in all_trials},
        "selected": key,
        "readoutHash": sha(path),
        "headParameters": int(fit["weight"].size),
    }
    report = work / "development.json"
    write(report, record)
    write(
        work / "lock.json",
        {"choice": key, "development": digest(report), "head": sha(path), "groups": GROUPS},
    )
    print(key, best, drift, engine.stats, flush=True)


def sealed(work):
    lock = read(work / "lock.json")
    report = work / "development.json"
    candidate = work / "readout.npz"
    dev = read(report)
    if (
        lock
        != {
            "choice": dev["selected"],
            "development": digest(report),
            "head": sha(candidate),
            "groups": GROUPS,
        }
        or dev["source"] != code()
        or dev["readoutHash"] != sha(candidate)
        or dev["enabled"]
    ):
        raise ValueError("Altered readout")
    with np.load(candidate, allow_pickle=False) as fitted:
        values = {k: v.item() if v.ndim == 0 else v for k, v in fitted.items()}
    if values["cutoff"] != dev["candidates"][lock["choice"]]["cutoff"]:
        raise ValueError("Changed cutoff")
    return lock, values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["dev", "fit", "held"])
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    folder = args.root / "pyrois-lab" / DIR
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    if args.phase == "fit":
        learn(folder, not args.cpu)
    else:
        extract(folder, not args.cpu, args.phase == "held")
