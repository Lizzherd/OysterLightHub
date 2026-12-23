"""Aethon 1.2.0 research head. No command writes to the installed Apollo assets."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for thread_limit in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[thread_limit] = "1"
from registry import RUNTIME

if RUNTIME.is_dir():
    sys.path.insert(0, str(RUNTIME))

import aethon
import train_aethon as base
from aethon_v12_data import (
    LOCK,
    SIZE,
    UNIFORM,
    digest,
    get,
    groups,
    np,
    plan,
    read,
    require,
    write,
)
from aethon_v12_metrics import N, bootstrap, choose, compare, matrix, metrics

BASE = aethon._ASSET
VERSION = "aethon-1.2.0"
FORMAT = "OysterLightLab/Apollo/AethonResidual/1"
FROZEN = aethon._decode(read(BASE))
PIXELS = SIZE[0] * SIZE[1]


def checkpoint(out, which):
    meta = read(out / (which + "-complete.json"))
    require(
        meta["protocol"] == LOCK
        and meta["manifest"] == digest(out / "manifest.json")
        and meta["encoder"] == digest(out / "encoder-config.json"),
        "Changed data or enrollment lock",
    )
    require(meta["providers"] == {"human": "CUDA", "clothes": "CUDA"}, "Expected CUDA inputs")
    return meta


def base_scores(x):
    mu, sd, weight, scale = FROZEN
    return (base.design(x, mu, sd) @ weight) * scale


def array(raw, shape):
    v = np.asarray(raw, dtype=np.float32)
    require(v.shape == shape and np.isfinite(v).all(), "Invalid numeric weights")
    return v


def decode(head):
    mean = array(head["mean"], (36,))
    std = array(head["std"], (36,))
    require((std > 0).all(), "Nonpositive normalizer")
    return (
        mean,
        std,
        array(head["w1"], (36, 64)),
        array(head["b1"], (64,)),
        array(head["w2"], (64, N)),
        array(head["b2"], (N,)),
    )


def residual(rows, params):
    m, s, w1, b1, w2, b2 = params
    hidden = ((rows - m) / s) @ w1 + b1
    hidden /= 1 + np.exp(-np.clip(hidden, -85, 85))
    return hidden @ w2 + b2


def average_residual(rows, nets):
    a, b = nets
    return (residual(rows, a) + residual(rows, b)) * np.float32(0.5)


def load_candidate(path):
    p = read(path)
    require(
        p["format"] == FORMAT
        and p["version"] == VERSION
        and p["protocol"] == LOCK
        and p["reference"] == digest(BASE)
        and p["input"] == list(aethon.INPUTS)
        and p["mapping"] == list(aethon.MAPPING)
        and p["labels"] == list(aethon.LABELS)
        and len(p["heads"]) == 2
        and 0 < p["fraction"] <= 1
        and 0 < p["scale"] <= 64,
        "Bad candidate metadata",
    )
    return [(decode(h)) for h in p["heads"]], p["fraction"], p["scale"]


def candidate_scores(x, loaded):
    nets, fraction, scale = loaded
    return (base_scores(x) + np.float32(fraction) * average_residual(x, nets)) * np.float32(scale)


def calibration(scores, truth):
    # Fit a scalar on a held-aside subset of *training images*. Uniform
    # samples only. A positive scalar cannot change the class ranking.
    require(scores.shape == (len(truth), N) and np.isfinite(scores).all(), "Invalid calibration matrix")
    z = scores.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    gold = z[np.arange(len(truth)), truth]
    low, high = 0.01, 64.0
    for _ in range(25):
        t = (low + high) * 0.5
        w = np.exp(z * t)
        slope = (((w * z).sum(axis=1) / w.sum(axis=1)) - gold).mean()
        if slope > 0:
            high = t
        else:
            low = t
    return float(np.float32((low + high) * 0.5))


def start_cuda():
    import apollo_compute as compute
    import torch

    require(compute.ACTIVE == "cuda" and torch.cuda.is_available(), "Aethon fit requires Apollo CUDA")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.5, (2200 * 2**20) / total))
    torch.cuda.reset_peak_memory_stats()
    return torch


def tensors(out, records, torch):
    from collections import Counter

    capacity = len(records) * (UNIFORM + 256)
    counts = np.zeros(N, dtype=np.int64)
    uniform = np.zeros(N, dtype=np.int64)
    labels_in_images = np.zeros(N, dtype=np.int64)
    expected = np.zeros(N, dtype=np.float64)
    x = torch.empty((capacity, 36), dtype=torch.float16, device="cuda")
    y = torch.empty(capacity, dtype=torch.uint8, device="cuda")
    w = torch.empty(capacity, dtype=torch.float32, device="cuda")
    n = 0
    first = np.zeros(36)
    second = np.zeros(36)
    lengths = Counter()
    # Upload in short groups to bound resident host memory.
    for k in range(0, len(records), 64):
        items = [get(out, "fit", r["key"]) for r in records[k : k + 64]]
        for _, b, _ in items:
            counts += np.bincount(b, minlength=N)
            uniform += np.bincount(b[:UNIFORM], minlength=N)
            labels_in_images += np.bincount(b, minlength=N) > 0
            lengths[len(b)] += 1
        raw, lab, weight = [np.concatenate(block) for block in zip(*items, strict=True)]
        expected += np.bincount(lab, weights=weight, minlength=N)
        normal = np.stack([a[:UNIFORM] for a, _, _ in items]).reshape(-1, 36).astype(np.float64)
        first += normal.sum(axis=0)
        second += (normal * normal).sum(axis=0)
        end = n + len(raw)
        for dest, frame in ((x, raw), (y, lab), (w, weight)):
            dest[n:end].copy_(torch.from_numpy(frame))
        n = end
    expected_uniform = len(records) * UNIFORM
    mu = first / expected_uniform
    sd = np.sqrt(np.maximum(second / expected_uniform - mu**2, 0))
    sd[sd < 1e-6] = 1
    require((expected > 0).all(), "No support for a class")
    info = {
        "images": len(records),
        "pixels": n,
        "uniformPixels": expected_uniform,
        "additionalRows": n - expected_uniform,
        "sourceImagesPerClass": labels_in_images.tolist(),
        "uniformLabelCount": uniform.tolist(),
        "augmentedLabelCount": counts.tolist(),
        "weightedLabelMass": expected.tolist(),
        "maxRowsPerImage": max(lengths),
        "minRowsPerImage": min(lengths),
    }
    return (x[:n], y[:n], w[:n]), (mu.astype("f"), sd.astype("f")), info


def fit_one(torch, arrays, stats, info, cfg, power, seed):
    opt = cfg["model"]
    X, Y, W = arrays
    mu, sd = stats

    def on_gpu(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    center, spread = map(on_gpu, (mu, sd))
    fm, fs, fw, ft = map(on_gpu, FROZEN)
    class_mass = np.asarray(info["weightedLabelMass"])
    prior = np.minimum(opt["classWeightCap"], (class_mass.max() / class_mass) ** power)
    importance = on_gpu(prior)
    torch.manual_seed(seed)
    nn = torch.nn
    model = nn.Sequential(
        nn.Linear(opt["input"], opt["hidden"]),
        nn.SiLU(),
        nn.Dropout(opt["dropout"]),
        nn.Linear(opt["hidden"], opt["output"]),
    ).to("cuda")
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=opt["lr"], weight_decay=opt["weightDecay"], foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, opt["epochs"], eta_min=opt["etaMin"])
    losses = []
    start = time.perf_counter()
    for epoch in range(opt["epochs"]):
        total = torch.zeros((), device="cuda")
        for indices in torch.randperm(len(X), device="cuda", dtype=torch.int32).split(opt["batch"]):
            inputs = X[indices].float()
            target = Y[indices].long()
            weights = W[indices] * importance[target]
            raw = (((inputs - fm) / fs) @ fw[:36] + fw[36]) * ft
            corrected = raw + model((inputs - center) / spread)
            loss = (
                nn.functional.cross_entropy(corrected, target, reduction="none") * weights
            ).sum() / weights.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        schedule.step()
        value = float(total.item() / len(X))
        require(math.isfinite(value), "Nonfinite optimization")
        losses.append(value)
        print(
            "power",
            power,
            "seed",
            seed,
            "CUDA epoch",
            epoch + 1,
            "loss",
            round(value, 5),
            "reserved MiB",
            round(torch.cuda.max_memory_reserved() / 2**20),
            flush=True,
        )
    model.eval()

    def read_tensor(z):
        return z.detach().cpu().tolist()

    head = {
        "seed": seed,
        "power": power,
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "w1": read_tensor(model[0].weight.T),
        "b1": read_tensor(model[0].bias),
        "w2": read_tensor(model[-1].weight.T),
        "b2": read_tensor(model[-1].bias),
    }
    check = X[:4096].float()
    with torch.inference_mode():
        out = model((check - center) / spread).cpu().numpy()
    drift = float(np.max(abs(residual(check.cpu().numpy(), decode(head)) - out)))
    require(drift < 0.0005, "CUDA / NumPy residual mismatch")
    return head, {
        "seed": seed,
        "power": power,
        "loss": losses,
        "epochs": len(losses),
        "steps": len(losses) * math.ceil(len(X) / opt["batch"]),
        "maxExportError": drift,
        "weights": prior.tolist(),
        "seconds": round(time.perf_counter() - start, 3),
    }


def train(out):
    cfg = plan(out)
    require(not (out / "training.json").exists(), "Training already sealed")
    records = groups(out)
    meta = checkpoint(out, "features")
    torch = start_cuda()
    print("Training", VERSION, "CUDA", torch.cuda.get_device_name(), flush=True)
    arrays, stats, info = tensors(out, records["fit"], torch)
    report = {
        "protocol": LOCK,
        "version": VERSION,
        "reference": digest(BASE),
        "manifest": meta["manifest"],
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "data": info,
        "heads": [],
    }
    opt = cfg["model"]
    for i, power in enumerate(opt["classPowers"]):
        for j, seed in enumerate(opt["seeds"]):
            dest = out / f"head-{i}-{j}.json"
            if not dest.exists():
                head, fit = fit_one(torch, arrays, stats, info, cfg, power, seed)
                write(
                    dest,
                    {
                        "protocol": LOCK,
                        "manifest": meta["manifest"],
                        "reference": digest(BASE),
                        "head": head,
                        "fit": fit,
                    },
                )
            saved = read(dest)
            require(
                saved["protocol"] == LOCK
                and saved["manifest"] == meta["manifest"]
                and saved["reference"] == digest(BASE)
                and saved["head"]["seed"] == seed
                and saved["head"]["power"] == power,
                "Incompatible training checkpoint",
            )
            report["heads"].append(dict(saved["fit"], sha256=digest(dest)))
            write(out / "train-progress.json", report)
    report["peakAllocatedMiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    report["peakReservedMiB"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    write(out / "training.json", report)


def prepared(out, cfg):
    report = read(out / "training.json")
    meta = checkpoint(out, "features")
    require(
        report["manifest"] == meta["manifest"]
        and report["protocol"] == LOCK
        and report["reference"] == digest(BASE),
        "Stale or missing training lock",
    )
    opt = cfg["model"]
    pairs = []
    for i, power in enumerate(opt["classPowers"]):
        heads = []
        for j, seed in enumerate(opt["seeds"]):
            src = out / f"head-{i}-{j}.json"
            row = report["heads"][len(opt["seeds"]) * i + j]
            require(
                row["sha256"] == digest(src) and row["power"] == power and seed == row["seed"],
                "Changed training weights",
            )
            heads.append(read(src)["head"])
        pairs.append(heads)
    return pairs


def calibrate(out, items, cfg, pairs):
    # Use every fourth uniformly sampled pixel from each independent calibration image.
    records = [get(out, "calibration", item["key"]) for item in items]
    rows, truth = [np.concatenate([r[i][::4] for r in records]) for i in (0, 1)]
    refs = base_scores(rows)
    filled = []
    for i, heads in enumerate(pairs):
        corrections = average_residual(rows, [decode(h) for h in heads])
        for k in cfg["model"]["fractions"]:
            temp = calibration(refs + np.float32(k) * corrections, truth)
            filled.append({"i": i, "power": heads[0]["power"], "fraction": k, "scale": temp})
    return filled


def log_losses(logits, truth):
    z = logits - logits.max(axis=1, keepdims=True)
    gold = z[np.arange(len(truth)), truth]
    return np.log(np.exp(z).sum(axis=1)) - gold


def collect(out, group, items, pairs, combos, diagnostic=None):
    n = len(items)
    stats = [{"dense": [], "uniform": [], "nll": 0.0} for _ in range(1 + len(combos))]
    networks = [[decode(h) for h in heads] for heads in pairs]
    for first in range(0, n, 4):
        batch = items[first : first + 4]
        chunk = [get(out, group, item["key"]) for item in batch]
        x, y = (np.concatenate([r[k] for r in chunk]) for k in range(2))
        raw = base_scores(x)
        truth = y.reshape(-1, PIXELS)
        points = np.stack(
            [
                np.random.default_rng(int(item["key"][:12], 16)).choice(PIXELS, UNIFORM, replace=False)
                for item in batch
            ]
        )
        sample = np.take_along_axis(truth, points, axis=1)

        def add(entry, z, truth=truth, points=points, sample=sample, y=y):
            guess = z.argmax(axis=1).reshape(-1, PIXELS)
            entry["nll"] += float(log_losses(z, y).sum(dtype=np.float64))
            entry["dense"].append(matrix(truth, guess))
            entry["uniform"].append(matrix(sample, np.take_along_axis(guess, points, axis=1)))

        add(stats[0], raw)
        for i, nets in enumerate(networks):
            correction = average_residual(x, nets)
            for record, combo in zip(stats[1:], combos, strict=True):
                if combo["i"] != i:
                    continue
                z = (raw + np.float32(combo["fraction"]) * correction) * np.float32(combo["scale"])
                add(record, z)
                if diagnostic is not None:
                    require(
                        len(combos) == 1 and group == "audit", "Diagnostics require a locked audit pair"
                    )
                    diagnostic.add(truth, raw, z)
        if (first + 4) % 80 == 0 or first + 4 >= n:
            print("Dense", group, min(first + 4, n), "/", n, flush=True)
    full = []
    book = []
    for r in stats:
        all_pixels = np.concatenate(r["dense"])
        full.append(all_pixels)
        record = {
            "dense": metrics(all_pixels, r["nll"] / (n * PIXELS)),
            "uniform": metrics(np.concatenate(r["uniform"]), None),
        }
        require(
            record["dense"]["images"] == n
            and record["dense"]["pixels"] == n * PIXELS
            and record["uniform"]["pixels"] == n * UNIFORM,
            "Incomplete metrics",
        )
        book.append(record)
    return full, book


def select(out):
    require(not (out / "selection.json").exists(), "Selection already sealed")
    cfg = plan(out)
    items = groups(out)
    pairs = prepared(out, cfg)
    combos = calibrate(out, items["calibration"], cfg, pairs)
    _, book = collect(out, "development", items["development"], pairs, combos)
    records = []
    for rule, score in zip(combos, book[1:], strict=True):
        check = compare(book[0], score, cfg)
        print(
            "Development",
            rule["power"],
            rule["fraction"],
            "mIoU",
            round(score["dense"]["foregroundMIoU"], 6),
            "gain",
            round(check["gain"], 6),
            "failed",
            [k for k, v in check["checks"].items() if not v],
            flush=True,
        )
        records.append(dict(rule, metrics=score, check=check))
    best = choose(records)
    cp = None
    if best is not None:
        pack = {
            "format": FORMAT,
            "version": VERSION,
            "protocol": LOCK,
            "reference": digest(BASE),
            "input": list(aethon.INPUTS),
            "labels": list(aethon.LABELS),
            "mapping": list(aethon.MAPPING),
            "fraction": best["fraction"],
            "scale": best["scale"],
            "heads": pairs[best["i"]],
        }
        path = out / "candidate.json"
        write(path, pack)
        load_candidate(path)
        cp = digest(path)
    decision = {
        "protocol": LOCK,
        "version": VERSION,
        "reference": digest(BASE),
        "manifest": digest(out / "manifest.json"),
        "training": digest(out / "training.json"),
        "split": "development",
        "calibrationImages": len(items["calibration"]),
        "calibrationPixels": len(items["calibration"]) * UNIFORM // 4,
        "baseline": book[0],
        "records": records,
        "chosenIndex": records.index(best) if best else None,
        "eligible": best is not None,
        "sha256": cp,
    }
    write(out / "selection.json", decision)
    print("Sealed development", decision["chosenIndex"], cp, flush=True)


def audit(out):
    from aethon_v12_diagnostics import Diagnostics

    require(not (out / "audit.json").exists(), "Audit already sealed")
    cfg = plan(out)
    items = groups(out)
    marker = checkpoint(out, "audit")
    decision = read(out / "selection.json")
    require(
        decision["protocol"] == LOCK
        and decision["eligible"]
        and decision["sha256"] == digest(out / "candidate.json")
        and decision["manifest"] == marker["manifest"]
        and decision["reference"] == digest(BASE)
        and decision["training"] == digest(out / "training.json"),
        "Changed selection",
    )
    pack = read(out / "candidate.json")
    load_candidate(out / "candidate.json")
    rule = {"i": 0, "fraction": pack["fraction"], "scale": pack["scale"]}
    diagnostic = Diagnostics(SIZE)
    mats, book = collect(out, "audit", items["audit"], [pack["heads"]], [rule], diagnostic)
    interval = bootstrap(mats[0], mats[1], cfg["seed"], cfg["gates"]["auditResamples"])
    verdict = compare(book[0], book[1], cfg, interval)
    result = {
        "protocol": LOCK,
        "version": VERSION,
        "selectionDigest": digest(out / "selection.json"),
        "split": "audit",
        "reference": digest(BASE),
        "candidate": decision["sha256"],
        "baseline": book[0],
        "metrics": book[1],
        "check": verdict,
        "resamples": cfg["gates"]["auditResamples"],
        "unit": "paired image",
        "diagnostic": diagnostic.report(),
    }
    write(out / "audit.json", result)
    print("Independent image audit", verdict, flush=True)


def report(out):
    from aethon_v12_diagnostics import add_recall

    cfg = plan(out)
    decision = read(out / "selection.json")
    split = read(out / "split.json")
    device = read(out / "encoder-config.json")
    training = read(out / "training.json")
    require(
        decision["training"] == digest(out / "training.json")
        and split["manifest"] == decision["manifest"]
        and digest(BASE) == decision["reference"]
        and decision["protocol"] == LOCK,
        "Changed selection inputs",
    )
    sealed = None
    replay = None
    deployed = None
    if decision["eligible"]:
        sealed = read(out / "audit.json")
        require(
            sealed["selectionDigest"] == digest(out / "selection.json")
            and sealed["candidate"] == digest(out / "candidate.json"),
            "Changed audit",
        )
        add_recall(sealed)
        if (out / "replay.json").exists():
            replay = read(out / "replay.json")
            require(replay["candidate"] == decision["sha256"], "Mismatched runtime benchmark")
        if (out / "runtime.json").exists():
            deployed = read(out / "runtime.json")
            require(deployed["candidate"] == decision["sha256"], "Mismatched release check")
            require(
                aethon.active_version() == VERSION and aethon._residual.RELEASE == decision["sha256"],
                "Use the approved runtime for release verification",
            )
    compact = []
    for row in decision["records"]:
        compact.append(
            {k: v for k, v in row.items() if k != "metrics"}
            | {
                "dense": {
                    k: row["metrics"]["dense"][k] for k in ("foregroundMIoU", "pixelAccuracy", "nll")
                },
                "uniformMIoU": row["metrics"]["uniform"]["foregroundMIoU"],
            }
        )
    selected = decision["records"][decision["chosenIndex"]] if decision["eligible"] else None
    report = {
        "protocol": LOCK,
        "version": VERSION,
        "format": FORMAT,
        "labels": list(aethon.LABELS),
        "workflow": "No automatic installation. Verify loaded default after separate release review.",
        "reference": aethon.VERSION,
        "trial": "No automatic release. ATR split by image, not verified author or identity.",
        "status": ("deployedAndReplayed" if deployed else "auditPassedNeedsReview")
        if sealed and sealed["check"]["passed"]
        else "keep1.0.0",
        "data": split,
        "hardware": device,
        "training": training,
        "gates": cfg["gates"],
        "runtimeReplay": replay,
        "deployment": deployed,
        "development": {
            "selectionDigest": digest(out / "selection.json"),
            "baseline": decision["baseline"],
            "calibrationImages": decision["calibrationImages"],
            "calibrationPixels": decision["calibrationPixels"],
            "candidateCount": len(compact),
            "records": compact,
            "selected": selected,
        },
        "audit": sealed,
    }
    write(out / "aethon_v12-validation.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "select", "audit", "report"))
    p.add_argument("output", type=Path)
    a = p.parse_args()
    {"train": train, "select": select, "audit": audit, "report": report}[a.action](a.output)
