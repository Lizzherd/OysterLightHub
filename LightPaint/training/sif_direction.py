"""Sif side-of-frame diagnostic experiment, independent of the release.

This experiment uses only training and validation author folds. It never reads
the external or new-author holdouts and does not export an inference model.
The label is a camera-relative cheek brightness difference, not a lamp angle.
"""

import argparse
import collections
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from fit import counts, dedupe, partition, sample_weights
from near_duplicates import image
from sif_samples import FACE_HASH, hash_file, locate

SIDE_VERSION = "1.3.1-side.dev.1"
SEED = 743
# Regions in the roll-compensated face frame. The two cheeks, eyes and every
# lateral point used by the official light targets are removed from all grids.
BOXES = [
    (0.05, 0.40, 0.19, 0.74),
    (0.30, 0.66, 0.23, 0.81),
    (0.55, 0.85, 0.10, 0.89),
    (0.08, 0.61, 0.71, 0.99),
    (0.08, 0.61, 0.00, 0.38),
    (0.04, 0.31, -0.13, 0.15),
    (0.06, 0.55, -0.55, -0.12),
    (0.45, 0.77, -0.38, -0.12),
    (0.05, 0.25, 0.13, 0.82),
    (0.05, 0.45, 0.93, 1.31),
    (0.35, 0.78, 0.82, 1.27),
    (0.61, 0.93, -0.41, 0.22),
    (0.15, 0.85, -0.59, 1.28),
]
# A region contributes six signed differences then six sign-invariant measures.
METRICS = [
    "medianDelta",
    "peakDelta",
    "shadowDelta",
    "redBlueDelta",
    "chromaDelta",
    "spreadDelta",
    "meanLight",
    "contrast",
    "deviation",
    "chroma",
    "share",
    "agreement",
]
GRID = 24
Q = (np.arange(GRID) + 0.5) / GRID
U = np.stack([np.broadcast_to((a + (b - a) * Q)[None, :], (GRID, GRID)) for a, b, _, _ in BOXES])
V = np.stack([np.broadcast_to((c + (d - c) * Q)[:, None], (GRID, GRID)) for _, _, c, d in BOXES])
SIGNS = np.array([-1, 1], dtype="float64")[:, None, None, None]
SPLIT = ["train", "validation"]


def geometry(face):
    # float32 reproduces the actual pixel selection of extract.candidate.
    a, b, n, c, d = np.asarray(face["points"], np.float32)
    w, h = face["w"], face["h"]
    centre = (a + b) * 0.5
    gap = np.linalg.norm(b - a)
    if (
        gap < 14
        or not 0.27 < gap / w < 0.70
        or w < max(36, 0.06 * min(face["width"], face["height"]))
    ):
        return
    direction = (b - a) / gap
    down = np.array([-direction[1], direction[0]])
    span = float(((c + d) * 0.5 - centre) @ down)
    yaw = float((n - centre) @ direction / gap)
    nose = float((n - centre) @ down / span) if span > 0 else 0.0
    if (
        abs(yaw) > 0.4
        or not 0.56 < span / gap < 1.55
        or abs(direction[1]) > 0.72
        or direction[0] <= 0
        or not 0 < nose < 1.15
        or (d - c) @ direction <= 0.15 * gap
    ):
        return
    points = list(zip([a, b], [1, -1], strict=True))
    cheeks = [
        (eye + down * span * 0.52 + toward * direction * gap * 0.045, max(2, gap * 0.135))
        for eye, toward in points
    ]
    exclude = cheeks + [(p, max(2, gap * 0.15)) for p in (a, b)]
    for sign in (-1, 1):
        exclude.extend(
            [
                (
                    centre + sign * direction * np.float32(w) * 0.58 + down * span * level,
                    max(2, np.float32(w) * 0.12),
                )
                for level in (-0.8, -0.3, 0.2, 0.7, 1.2)
            ]
        )
    return (
        centre,
        direction,
        down,
        gap,
        span,
        cheeks,
        exclude,
        [yaw, direction[1], nose, span / gap, gap / w, w / h],
    )


def disk(shape, point, radius):
    y, x = np.ogrid[: shape[0], : shape[1]]
    # Restrict to the bounding box for large portrait frames.
    left, top = max(0, int(point[0] - radius)), max(0, int(point[1] - radius))
    right, bottom = (
        min(shape[1], int(point[0] + radius) + 1),
        min(shape[0], int(point[1] + radius) + 1),
    )
    xx = x[:, left:right]
    yy = y[top:bottom, :]
    v, u = np.nonzero((xx + 0.5 - point[0]) ** 2 + (yy + 0.5 - point[1]) ** 2 <= radius**2)
    return v + top, u + left


def target(rgb, geo):
    # The only place that reads target pixels.
    val = [
        np.median(rgb[disk(rgb.shape, pt, r)], axis=0) @ [0.2126, 0.7152, 0.0722]
        for pt, r in geo[5]
    ]
    return float(val[1] - val[0])


def features(rgb, geo):
    mid, axis, down, gap, span, _, exclude, angles = geo
    height, width = rgb.shape[:2]
    u = mid[0] + SIGNS * U * gap * axis[0] + V * span * down[0]
    # Break exact pixel-boundary ties towards opposite sides on each half.
    # Always flooring x would silently break horizontal mirror augmentation.
    x = np.where(SIGNS < 0, np.floor(u), np.ceil(u) - 1).astype(np.int32)
    y = np.floor(mid[1] + SIGNS * U * gap * axis[1] + V * span * down[1]).astype(np.int32)
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    for p, r in exclude:
        valid &= (x + 0.5 - p[0]) ** 2 + (y + 0.5 - p[1]) ** 2 > (r + max(2, 0.1 * gap)) ** 2
    valid = valid[0] & valid[1]
    # Read only paired, non-target pixels and never use neighbouring interpolation.
    group = np.nonzero(valid)[0]
    pix = rgb[y[:, valid], x[:, valid]].astype(np.float64)
    lum = pix @ [0.2126, 0.7152, 0.0722]
    chroma = pix.max(axis=2) - pix.min(axis=2)
    red = pix[:, :, 0] - pix[:, :, 2]
    counts = np.bincount(group, minlength=len(BOXES))
    result = []
    start = 0
    for n in counts:
        hi = start + n
        if n < 12:
            result.extend([0] * len(METRICS))
        else:
            z = lum[:, start:hi]
            delta = z[1] - z[0]
            med = np.median(delta)
            lo, p50, top = np.percentile(z, [15, 50, 85], axis=1)
            rb = np.median(red[:, start:hi], axis=1)
            sat = np.median(chroma[:, start:hi], axis=1)
            result.extend(
                [
                    med,
                    top[1] - top[0],
                    lo[1] - lo[0],
                    rb[1] - rb[0],
                    sat[1] - sat[0],
                    np.ptp(z[1]) - np.ptp(z[0]),
                    p50.mean(),
                    (top - lo).mean(),
                    np.median(np.abs(delta - med)),
                    sat.mean(),
                    n / (GRID * GRID),
                    abs(np.sign(delta).mean()),
                ]
            )
        start = hi
    result.extend(angles)
    return np.asarray(result, float).round(5)


def screen(manifest, detector):
    folder = manifest.resolve().parent
    measured = manifest.with_name(manifest.stem + "-obs.ndjson")

    def entries(path):
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if partition(r["author"]) in SPLIT:
                        yield r

    photos = {r["id"]: r for r in entries(manifest)}
    event = collections.Counter()
    for r in entries(measured):
        if "light" not in r or r.get("excluded"):
            continue
        part = partition(r["author"])
        if manifest.stem != "clean12-base" and part != "train":
            continue
        item = photos[r["id"]]
        file = (folder / item["file"]).resolve(strict=True)
        if not file.is_relative_to(folder) or hash_file(file) != r["bytesHash"]:
            raise ValueError("Pixels changed")
        bgr = image(folder, item)
        face = locate(bgr, detector)
        if not face or abs(face["score"] - r["quality"]) > 0.00055:
            raise ValueError("Incompatible geometry")
        geo = geometry(face)
        if not geo:
            event["ineligible"] += 1
            continue
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        signed = target(rgb, geo)
        if abs(abs(signed) - r["light"][0]) > 0.00051:
            raise ValueError("Target differs from existing cheek-gap label")
        x = features(rgb, geo)
        if event[part] < 35:
            check = rgb.copy()
            for p, rad in geo[6]:
                check[disk(rgb.shape, p, rad)] = [2, 233, 129]
            if not np.array_equal(features(check, geo), x):
                raise ValueError("Target overlap")
            event["poisonChecks"] += 1
        result = {
            k: r[k]
            for k in (
                "author",
                "id",
                "work",
                "source",
                "interest",
                "views",
                "hash",
                "mirror",
                "bytesHash",
            )
        }
        result.update(delta=round(signed, 5), split=part, x=x.tolist())
        event[part] += 1
        if (event["train"] + event["validation"]) % 1000 == 0:
            print(manifest.stem, dict(event), flush=True)
        yield result
    print(manifest.stem, dict(event), flush=True)


def prepare(args):
    base = args.source
    detector = base / "yunet.onnx"
    cv.setNumThreads(1)
    if hash_file(detector) != FACE_HASH:
        raise ValueError("Use matching YuNet")
    tmp = args.cache.with_suffix(".pending")
    with tmp.open("w", encoding="utf8") as f:
        for source in ["clean12-base", "odin13-train", "art-clean"]:
            for entry in screen(base / (source + ".ndjson"), detector):
                print(json.dumps(entry, allow_nan=False, separators=(",", ":")), file=f)
    tmp.replace(args.cache)


# Model selection takes place in author-held training folds. The independent
# validation labels are consumed only after freezing weights and thresholds.
THRESHOLD = 12.0
FOLDS = 4
SIZES = (64, 32)
EPOCHS = 24
SEEDS = 3
K = 64
BATCH = 128
MIRROR = np.array(([-1] * 6 + [1] * 6) * len(BOXES) + [-1, -1, 1, 1, 1, 1], np.float32)
CANDIDATES = ("pairedMedian", "neighbors64", "ordinalNet", "contrastNet", "blend")
POLICY = {"coverage": 0.08, "rightSign": 0.93, "strongCorrect": 0.80, "authors": 30}
SCREEN = {"coverage": 0.08, "rightSign": 0.95, "strongCorrect": 0.82, "authors": 80}
LIMIT = 400 * 1024**2


def fold(author):
    code = hashlib.sha256(("sif-side-v1/" + author).encode()).hexdigest()
    return int(code[:8], 16) % FOLDS


def load_rows(path, parts):
    rows = []
    authors = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") not in SPLIT or r["split"] != partition(r["author"]):
                raise ValueError("Unexpected holdout or inconsistent group")
            if r["split"] not in parts:
                continue
            if not r["author"] or authors.setdefault(r["work"], r["author"]) != r["author"]:
                raise ValueError("Inconsistent author group")
            if (
                len(r["x"]) != len(MIRROR)
                or not np.isfinite(r["x"]).all()
                or not np.isfinite(r["delta"])
                or abs(r["delta"]) > 255
            ):
                raise ValueError("Invalid features")
            rows.append(r)
    if len({r["id"] for r in rows}) != len(rows) or len(list(dedupe(rows))) != len(rows):
        raise ValueError("Duplicate or mirrored near-duplicate")
    return rows


def digest(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    return h.hexdigest()


def gpu_setup():
    global torch
    import os

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Check your CUDA-enabled PyTorch installation.")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, (LIMIT - 1024**2) / torch.cuda.get_device_properties(0).total_memory), 0
    )
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED)


def device_report():
    alloc = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if max(alloc, reserved) >= LIMIT:
        raise RuntimeError("Exceeded memory budget")
    return {
        "device": "cuda:0",
        "name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "allocatedPeakMiB": round(alloc / 1024**2, 3),
        "reservedPeakMiB": round(reserved / 1024**2, 3),
        "tf32": False,
        "cpuThreads": torch.get_num_threads(),
    }


def tensor(v):
    return torch.as_tensor(v, dtype=torch.float32, device="cuda:0")


def nearest(bank, query):
    # Stream squared distances instead of allocating the full query-by-bank grid.
    bn = bank.square().sum(1)
    selected = []
    for q in query.split(BATCH):
        dist = q.square().sum(1, keepdim=True) + bn[None, :] - 2 * (q @ bank.T)
        selected.append(torch.topk(dist, K, largest=False, sorted=True))
    return tuple(torch.cat(seq, 0) for seq in zip(*selected, strict=True))


def benchmark(bank, query):
    # Equal resident tensors, excluding transfers. Row order is deterministic.
    q = query[: min(512, len(query))]
    results = {}
    timings = {}
    for platform, b, x in [("cpu", bank.cpu(), q.cpu()), ("cuda", bank, q)]:
        for _ in range(2):
            nearest(b, x)
        if b.is_cuda:
            torch.cuda.synchronize()
        ms = []
        for _ in range(7):
            t = perf_counter()
            d, ids = nearest(b, x)
            if b.is_cuda:
                torch.cuda.synchronize()
            ms.append((perf_counter() - t) * 1000)
        results[platform] = (d.cpu().numpy(), ids.cpu().numpy())
        timings[platform] = round(float(np.median(ms)), 4)
    cd, ci = results["cpu"]
    gd, gi = results["cuda"]
    disagreement = np.sum(np.any(np.sort(ci, axis=1) != np.sort(gi, axis=1), axis=1))
    # Numerically tied distances may swap order or replace the kth neighbor.
    max_err = float(np.max(np.abs(cd - gd)))
    if not np.allclose(cd, gd, atol=5e-4, rtol=1e-5) or disagreement > 0.01 * len(q):
        raise ValueError("CPU/CUDA neighbor discrepancy")
    return {
        "metric": "squared L2 and sorted top-k on resident float32 tensors",
        "queries": len(q),
        "bankRows": len(bank),
        "dimensions": bank.size(1),
        "k": K,
        "batch": BATCH,
        "warmups": 2,
        "measurements": 7,
        "medianMs": timings,
        "speedup": round(timings["cpu"] / timings["cuda"], 2),
        "top1Matches": int(np.sum(ci[:, 0] == gi[:, 0])),
        "topKSetMatches": int(len(q) - disagreement),
        "maxDistanceError": round(max_err, 8),
    }


def build_net(outputs):
    nn = torch.nn
    return nn.Sequential(
        nn.Linear(len(MIRROR), SIZES[0]),
        nn.SiLU(),
        nn.Dropout(0.16),
        nn.Linear(*SIZES),
        nn.SiLU(),
        nn.Linear(SIZES[-1], outputs),
    ).cuda()


def train_net(bank, y, w, objective, seed):
    torch.manual_seed(seed)
    ordinal = objective == "ordinalNet"
    net = build_net(3 if ordinal else 1)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
    klass = (y >= THRESHOLD).long() - (y <= -THRESHOLD).long() + 1
    scale = (y / 24.0).clamp(-3.0, 3.0)
    avg = w.mean()
    for epoch in range(EPOCHS):
        if epoch == 18:
            optim.param_groups[0]["lr"] = 0.0009
        for idx in torch.randperm(len(bank), device="cuda:0").split(512):
            prediction = net(bank[idx])
            if ordinal:
                loss = torch.nn.functional.cross_entropy(prediction, klass[idx], reduction="none")
            else:
                loss = torch.nn.functional.smooth_l1_loss(
                    prediction[:, 0], scale[idx], reduction="none", beta=0.4
                )
            optim.zero_grad(set_to_none=True)
            ((w[idx] / avg) * loss).mean().backward()
            optim.step()
    net.eval()
    return net


def signed_score(net, x, objective):
    if objective == "ordinalNet":
        p = torch.softmax(net(x), 1)
        return p[:, 2] - p[:, 0]
    return torch.tanh(net(x)[:, 0])


def train(train_rows):
    x = tensor([r["x"] for r in train_rows])
    y = tensor([r["delta"] for r in train_rows])
    w = tensor(sample_weights(train_rows))
    bank = torch.cat([x, x * tensor(MIRROR)])
    y = torch.cat([y, -y])
    w = torch.cat([w, w])
    mean = bank.mean(0)
    # Force exact zero means for antisymmetric features.
    mean[tensor(MIRROR) < 0] = 0
    std = bank.std(0).clamp(min=0.0001)
    bank = ((bank - mean) / std).clamp(-4.0, 4.0)
    nets = {
        name: [train_net(bank, y, w, name, SEED + i) for i in range(SEEDS)]
        for name in ["ordinalNet", "contrastNet"]
    }
    return {"bank": bank, "y": y, "weights": w, "mean": mean, "std": std, "nets": nets}


def predict(model, rows, *, time_trial=False, flipped=False):
    x = tensor([r["x"] for r in rows])
    if flipped:
        x = x * tensor(MIRROR)
    out = {"pairedMedian": x[:, len(METRICS)]}
    x = ((x - model["mean"]) / model["std"]).clamp(-4.0, 4.0)
    bank = model["bank"]
    wall = benchmark(bank, x) if time_trial else None
    with torch.no_grad():
        _, ids = nearest(bank, x)
        w = model["weights"][ids]
        y = model["y"][ids]
        out["neighbors64"] = ((y / THRESHOLD).clamp(-1, 1) * w).sum(1) / w.sum(1)
        for name, nets in model["nets"].items():
            out[name] = torch.stack(
                [
                    0.5 * (signed_score(net, x, name) - signed_score(net, x * tensor(MIRROR), name))
                    for net in nets
                ]
            ).mean(0)
        out["blend"] = 0.5 * (out["ordinalNet"] + out["contrastNet"])
    return {key: v.cpu().numpy().copy() for key, v in out.items()}, wall


def save(model, path):
    # A private, pickle-free snapshot for one evaluation, never a shipped artifact.
    arrays = {key: val.cpu().numpy() for key, val in model.items() if key != "nets"}
    for name, nets in model["nets"].items():
        for i, net in enumerate(nets):
            for key, v in net.state_dict().items():
                arrays[f"{name}/{i}/{key}"] = v.cpu().numpy()
    with path.open("wb") as f:
        np.savez(f, **arrays)


def restore(path):
    with np.load(path, allow_pickle=False) as f:
        model = {key: tensor(f[key]) for key in ["bank", "y", "weights", "mean", "std"]}
        nets = {}
        for name, n in [("ordinalNet", 3), ("contrastNet", 1)]:
            nets[name] = []
            for i in range(SEEDS):
                net = build_net(n)
                net.load_state_dict({k: tensor(f[f"{name}/{i}/{k}"]) for k in net.state_dict()})
                net.eval()
                nets[name].append(net)
        model["nets"] = nets
    return model


def quantify(rows, scores, threshold, bootstrap=False):
    y = np.array([r["delta"] for r in rows], float)
    hit = np.abs(scores) >= threshold
    sign = y * scores > 0
    strong = np.abs(y) >= THRESHOLD
    success = sign & strong

    def n(mask):
        return int(np.sum(mask))

    groups, group = np.unique([r["author"] for r in rows], return_inverse=True)
    sizes = np.bincount(group, minlength=len(groups))
    taken = np.bincount(group, weights=hit, minlength=len(groups))
    active = taken > 0

    def macro(mask):
        return np.bincount(group, weights=mask & hit, minlength=len(groups))[active] / taken[active]

    ag_sign, ag_useful = macro(sign), macro(success)
    # The same trigger has its own left/right diagnostics for bias.
    result = {
        "images": len(rows),
        "authors": n(active),
        "availableAuthors": len(groups),
        "strongImages": n(strong),
        "triggered": n(hit),
        "coverage": n(hit) / len(rows),
        "rightSign": n(hit & sign) / max(1, n(hit)),
        "strongCorrect": n(hit & success) / max(1, n(hit)),
        "weakTriggers": n(hit & ~strong),
        "strongWrong": n(hit & strong & ~sign),
        "strongRecall": n(hit & success) / max(1, n(strong)),
        "rightSignAuthorMean": float(ag_sign.mean()) if n(active) else 0.0,
        "strongCorrectAuthorMean": float(ag_useful.mean()) if n(active) else 0.0,
        "coverageAuthorMean": float((taken / sizes).mean()),
    }
    for key, m in [("left", scores < 0), ("right", scores > 0)]:
        result[key] = {
            "count": n(hit & m),
            "strongCorrect": n(hit & m & success) / max(1, n(hit & m)),
            "rightSign": n(hit & m & sign) / max(1, n(hit & m)),
        }
    if bootstrap and n(active):
        rng = np.random.default_rng(SEED)
        indices = rng.integers(0, n(active), size=(2000, n(active)))
        for key, value in [("strongCorrect", ag_useful), ("rightSign", ag_sign)]:
            result[key + "Author95"] = np.percentile(value[indices].mean(1), [2.5, 97.5]).tolist()
    return result


def passes(result, policy):
    required = all(result[k] >= v for k, v in policy.items())
    return required and all(
        result[k + "AuthorMean"] >= policy[k] for k in ("rightSign", "strongCorrect")
    )


def threshold_search(rows, scores):
    # Evaluate at the 1% quantiles of training out-of-fold scores only.
    for size in range(100, 7, -1):
        threshold = float(np.quantile(abs(scores), 1 - size / 100))
        status = quantify(rows, scores, threshold)
        if passes(status, SCREEN):
            return {"threshold": threshold, "accepted": True, "metrics": status}
    threshold = float(np.quantile(abs(scores), 0.9))
    return {"threshold": threshold, "accepted": False, "metrics": quantify(rows, scores, threshold)}


def freeze(args):
    rows = load_rows(args.cache, ["train"])
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    folds = np.array([fold(r["author"]) for r in rows])
    all_results = {name: np.zeros(len(rows)) for name in CANDIDATES}
    sizes = []
    start = perf_counter()
    for f in range(FOLDS):
        valid = folds == f
        seen = [r for r, v in zip(rows, valid, strict=True) if not v]
        test = [r for r, v in zip(rows, valid, strict=True) if v]
        if not test or not seen or {r["author"] for r in seen} & {r["author"] for r in test}:
            raise ValueError("Invalid inner folds")
        model = train(seen)
        predictions, wall = predict(model, test, time_trial=(f == 0))
        if f == 0:
            benchmark_data = wall
            print("CPU/CUDA measurement", wall, flush=True)
        for name, v in predictions.items():
            all_results[name][valid] = v
        sizes.append(counts(test))
        print(
            "Fold",
            f + 1,
            "of",
            FOLDS,
            "complete",
            len(test),
            round(perf_counter() - start, 2),
            flush=True,
        )
        del model
    stats = {name: threshold_search(rows, prediction) for name, prediction in all_results.items()}
    accepted = [name for name in stats if stats[name]["accepted"]]
    if not accepted:
        raise RuntimeError("No candidates meet the training-fold requirements")
    best = max(accepted, key=lambda k: stats[k]["metrics"]["strongRecall"])
    print("OOF choice", best, json.dumps(stats[best]), flush=True)
    model = train(rows)
    save(model, root / "candidate.npz")
    info = {
        "version": SIDE_VERSION,
        "target": "camera-right minus camera-left median-RGB cheek luminance, 0-255",
        "threshold": THRESHOLD,
        "seed": SEED,
        "limits": {"training": SCREEN, "validation": POLICY},
        "inputs": {
            "train": counts(rows),
            "trainingDigest": digest(rows),
            "detectorSha256": FACE_HASH,
            "boxes": len(BOXES),
            "features": len(MIRROR),
            "folds": sizes,
        },
        "candidate": {
            "name": best,
            "selection": "max strongRecall after train-only 4-fold author screen",
            "trainOOF": stats,
            "hiddenWidths": SIZES,
            "epochs": EPOCHS,
            "seedsPerNet": SEEDS,
            "snapshotSha256": hash_file(root / "candidate.npz"),
        },
        "performance": {
            "fit": device_report(),
            "sample": benchmark_data,
            "fitWallSeconds": round(perf_counter() - start, 2),
        },
    }
    (root / "locked.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", "utf8")
    print("Frozen", info["performance"]["fit"], flush=True)


def paired_effect(rows, scores, limits, base, model):
    """Bootstrap whole author groups. Metrics below are pooled image ratios."""
    _, group = np.unique([r["author"] for r in rows], return_inverse=True)
    y = np.asarray([r["delta"] for r in rows], float)
    strong = np.abs(y) >= THRESHOLD

    def grouped(mask):
        return np.bincount(group, weights=mask)

    def ratio(num, den):
        return num / np.maximum(den, 1)

    def summarize(name):
        v = scores[name]
        hit = abs(v) >= limits[name]
        good = strong & hit & (v * y > 0)
        return np.stack([grouped(hit), grouped(good), grouped(strong)], 1)

    table = summarize(base)
    draw = np.random.default_rng(SEED).integers(0, len(table), size=(2000, len(table)))

    def metrics(t):
        a = np.vstack([t.sum(0), t[draw].sum(1)])
        return np.stack([ratio(a[:, 1], a[:, 0]), ratio(a[:, 1], a[:, 2])], 1)

    effect = metrics(summarize(model)) - metrics(table)
    result = {}
    for j, key in enumerate(["strongCorrect", "strongRecall"]):
        result[key] = {
            "delta": float(effect[0, j]),
            "authorBootstrap95": np.percentile(effect[1:, j], [2.5, 97.5]).tolist(),
        }
    return result


def diagnostic(rows, scores, candidate):
    # Secondary diagnostics do not alter the selected model or cutoff. The
    # matched-coverage comparator ranks predictions without looking at labels.
    chosen = candidate["name"]
    base = "pairedMedian"
    cut = {k: v["threshold"] for k, v in candidate["trainOOF"].items()}
    size = int((abs(scores[chosen]) >= cut[chosen]).sum())
    matched = dict(cut)
    if size:
        matched[base] = float(np.sort(abs(scores[base]))[-size])
    result = {
        "fixedThresholds": paired_effect(rows, scores, cut, base, chosen),
        "pairedMedianAtMatchedCoverage": quantify(rows, scores[base], matched[base]),
        "matchedCoverage": paired_effect(rows, scores, matched, base, chosen),
    }
    x = np.asarray([r["x"] for r in rows])
    angled = (abs(x[:, -6]) >= 0.2) | (abs(x[:, -5]) >= 0.3)
    segments = {}
    for key, mask in [("lowYawRoll", ~angled), ("highYawOrRoll", angled)]:
        if int(mask.sum()) >= 50:
            sub = [r for r, keep in zip(rows, mask, strict=True) if keep]
            segments[key] = quantify(sub, scores[chosen][mask], cut[chosen])
    result["pose"] = segments
    return result


def validate(args):
    root = args.directory
    info = json.loads((root / "locked.json").read_text(encoding="utf8"))
    candidate = info["candidate"]
    if (
        info["version"] != SIDE_VERSION
        or info["limits"]["validation"] != POLICY
        or info["threshold"] != THRESHOLD
        or hash_file(root / "candidate.npz") != candidate["snapshotSha256"]
    ):
        raise ValueError("Frozen snapshot mismatch")
    all_rows = load_rows(args.cache, SPLIT)
    rows = [r for r in all_rows if r["split"] == "validation"]
    train_rows = [r for r in all_rows if r["split"] == "train"]
    if digest(train_rows) != info["inputs"]["trainingDigest"]:
        raise ValueError("Training data changed")
    if {r["author"] for r in train_rows} & {r["author"] for r in rows}:
        raise ValueError("Shared author across validation boundary")
    if not rows:
        raise ValueError("No validation data")
    info["inputs"]["validation"] = counts(rows)
    info["inputs"]["validationDigest"] = digest(rows)
    model = restore(root / "candidate.npz")
    predictions, _ = predict(model, rows)
    reverse, _ = predict(model, rows, flipped=True)
    chosen = candidate["name"]
    results = {}
    for name, v in predictions.items():
        cutoff = candidate["trainOOF"][name]["threshold"]
        m = quantify(rows, v, cutoff, bootstrap=True)
        m["maxFeatureFlipMismatch"] = float(np.max(np.abs(v + reverse[name])))
        m["flippedTriggerMismatch"] = int(
            np.sum((abs(v) >= cutoff) != (abs(reverse[name]) >= cutoff))
        )
        m["accepted"] = bool(passes(m, POLICY) and m["flippedTriggerMismatch"] == 0)
        results[name] = m
    info["validation"] = results
    info["diagnosticsVersusPairedMedian"] = diagnostic(rows, predictions, candidate)
    info["status"] = (
        "pending-new-independent-holdout" if results[chosen]["accepted"] else "rejected"
    )
    info["performance"]["validate"] = device_report()
    info["production"] = False
    info["scope"] = (
        "No test, external or new-author evaluation. A brighter cheek is not a light-source direction."
    )
    args.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", "utf8")
    print(chosen, info["status"], json.dumps(results[chosen]), flush=True)
    print(info["performance"]["validate"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    collect = modes.add_parser("prepare")
    collect.add_argument("source", type=Path)
    collect.add_argument("cache", type=Path)
    for mode in ("fit", "validate"):
        task = modes.add_parser(mode)
        task.add_argument("cache", type=Path)
        task.add_argument(
            "directory", type=Path, help="Private snapshot directory, outside repository"
        )
        if mode == "validate":
            task.add_argument("output", type=Path)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(args)
        return
    gpu_setup()
    try:
        if args.mode == "fit":
            freeze(args)
        else:
            validate(args)
    finally:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
