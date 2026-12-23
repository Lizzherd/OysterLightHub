"""Fit Aethon's linear clothing-logit adapter from the ATR-fusion/v1 cache.

Fits frozen linear-fusion candidates on train, selects by validation only,
then evaluates the locked candidate and baseline on test. No GPU or network.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Read-only clothing_samples.py output")
    parser.add_argument("output", type=Path, help="Local research folder, separate from the cache")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    # Set the thread budget before importing NumPy and its BLAS backend.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = str(args.threads)

import numpy as np
import aethon

CLASSES = len(aethon.LABELS)
SPLITS = {"train": 640, "validation": 160, "test": 200}
PIXELS = 2048
# Predeclared validation search. The highest foreground mIoU wins.
BETAS = (0.0, 0.15, 0.25, 0.4, 0.6)
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
MIN_MIOU_GAIN = 0.002
MAX_ACC_DROP = 0.002


def inventory(cache):
    groups = {split: [] for split in SPLITS}
    for path in sorted(cache.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            split = str(data["split"])
            if str(data["protocol"]) != aethon.PROTOCOL or split not in groups:
                raise ValueError(f"Unexpected cache protocol in {path.name}")
        groups[split].append(path)
    counts = {key: len(paths) for key, paths in groups.items()}
    if counts != SPLITS:
        raise ValueError(f"Expected {SPLITS}, got {counts}")
    return groups


def load(paths):
    x = np.empty((len(paths) * PIXELS, 36), dtype=np.float32)
    y = np.empty(len(x), dtype=np.uint8)
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            p, q = data["x"], data["y"]
            if (p.shape != (PIXELS, 36) or q.shape != (PIXELS,)
                    or p.dtype != np.float16 or q.dtype != np.uint8
                    or not np.isfinite(p).all() or q.max() >= CLASSES):
                raise ValueError(f"Unexpected logits or labels in {path.name}")
            span = slice(i * PIXELS, (i + 1) * PIXELS)
            x[span], y[span] = p, q
    return x, y


def metrics(pred, y):
    confusion = np.bincount(y.astype(np.int64) * CLASSES + pred,
                            minlength=CLASSES ** 2).reshape(CLASSES, CLASSES)
    hit = np.diag(confusion)
    support = confusion.sum(1)
    union = support + confusion.sum(0) - hit
    iou = [float(v / n) if n else None for v, n in zip(hit, union)]
    present = [v for v in iou[1:] if v is not None]
    return {
        "pixel_accuracy": float(hit.sum() / len(y)),
        "foreground_mIoU": float(np.mean(present)) if present else None,
        "foreground_classes_scored": len(present),
        "per_class_IoU": iou,
        "support": support.tolist(),
        "pixels": int(len(y)),
    }


def baseline(x, y):
    # Match B2's original winner, then collapse paired ATR labels.
    pred = np.asarray(aethon.MAPPING)[np.argmax(x[:, 18:], axis=1)]
    return metrics(pred, y)


def design(x, mean, std):
    z = np.empty((len(x), 37), dtype=np.float32)
    np.subtract(x, mean, out=z[:, :36])
    z[:, :36] /= std
    z[:, 36] = 1
    return z


def fit_candidates(x, y):
    """Compute per-class 37x37 sufficient statistics once, in small blocks."""
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1
    hits = np.bincount(y, minlength=CLASSES).astype(np.float64)
    if (hits == 0).any():
        raise ValueError("Every label must be represented in training")
    grams = np.zeros((CLASSES, 37, 37), dtype=np.float64)
    for k in range(0, len(x), 32768):
        part = slice(k, k + 32768)
        z = design(x[part], mean, std).astype(np.float64)
        for cls in range(CLASSES):
            rows = z[y[part] == cls]
            grams[cls] += rows.T @ rows
    inverse = 1.0 / hits
    for beta in BETAS:
        weights = (1.0 - beta) + beta * inverse / inverse.mean()
        weighted = grams * weights[:, None, None]
        a = weighted.sum(axis=0)
        # The last column is the per-class sum of the design rows (intercept=1).
        b = weighted[:, :, -1].T
        for alpha in ALPHAS:
            w = np.linalg.solve(a + alpha * np.eye(37), b).astype(np.float32)
            yield beta, alpha, mean, std, w


def calibrate(x, y, mean, std, weights):
    """Positive, class-independent scaling for Apollo's softmax confidence.

    Fit one scalar by minimizing train-only cross entropy on every 16th
    pre-randomized pixel. This preserves the order of all class scores.
    """
    values = (design(x[::16], mean, std) @ weights).astype(np.float64)
    values -= values.max(1, keepdims=True)
    correct = values[np.arange(len(values)), y[::16]]

    def nll(scale):
        return float((np.log(np.exp(values * scale).sum(1)) - scale * correct).mean())

    low, high = 0.01, 64.0
    for _ in range(24):
        mid = (low + high) / 2
        exp = np.exp(values * mid)
        derivative = ((exp * values).sum(1) / exp.sum(1) - correct).mean()
        if derivative > 0:
            high = mid
        else:
            low = mid
    scale = float(np.float32((low + high) / 2))
    return {"logit_scale": scale, "train_pixels": len(values), "train_nll_before": nll(1),
            "train_nll_after": nll(scale), "strategy": "one positive scalar, every 16th training sample"}


def release_gate(base, chosen):
    d1 = chosen["foreground_mIoU"] - base["foreground_mIoU"]
    d2 = chosen["pixel_accuracy"] - base["pixel_accuracy"]
    return {
        "split": "validation",
        "min_mIoU_gain": MIN_MIOU_GAIN, "max_accuracy_drop": MAX_ACC_DROP,
        "foreground_mIoU_change": d1, "pixel_accuracy_change": d2,
        "accepted": d1 >= MIN_MIOU_GAIN and d2 >= -MAX_ACC_DROP,
    }


def digest_cache(cache):
    digest = sha256()
    for path in sorted(cache.glob("*.npz")):
        digest.update(path.name.encode("utf-8"))
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def serialize(payload):
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def check_export(payload, x, y, reference):
    """Compare the JSON-loaded channel-first kernel to the training equations."""
    params = aethon._decode(json.loads(payload))
    # Group sampled pixels into strips. The head has no spatial operations.
    body = x[:, :18].T.reshape(18, -1, 128)
    gear = x[:, 18:].T.reshape(18, -1, 128)
    actual = aethon._apply(body, gear, params).reshape(CLASSES, -1).T
    predictions = np.argmax(actual, axis=1)
    drift = float(np.abs(reference - actual).max())
    changed = int((predictions != reference.argmax(axis=1)).sum())
    if drift > 1e-4 or changed:
        raise RuntimeError(f"Export mismatch: {drift} max logit difference, {changed} changed")
    return metrics(predictions, y), {"max_abs_logit_error": drift, "changed_argmax": changed}


def main(args):
    if args.output.resolve() == args.cache.resolve() or args.cache.resolve() in args.output.resolve().parents:
        raise ValueError("Use a different folder for outputs")
    groups = inventory(args.cache)
    train_x, train_y = load(groups["train"])
    val_x, val_y = load(groups["validation"])
    val_base = baseline(val_x, val_y)
    trials = []
    best, best_key = None, None
    for beta, alpha, mean, std, w in fit_candidates(train_x, train_y):
        conf = design(val_x, mean, std) @ w
        val = metrics(conf.argmax(1), val_y)
        trials.append({"beta": beta, "alpha": alpha, "validation": val})
        key = (val["foreground_mIoU"], val["pixel_accuracy"])
        if best is None or key > best_key:
            best, best_key = (beta, alpha, mean, std, w, val), key
    beta, alpha, mean, std, w, val = best
    gate = release_gate(val_base, val)
    calibration = calibrate(train_x, train_y, mean, std, w)
    del train_x, train_y
    scale = calibration["logit_scale"]
    params = {
        "format": aethon.FORMAT, "version": aethon.VERSION, "protocol": aethon.PROTOCOL,
        "input": {"order": list(aethon.INPUTS), "body_channels": 18, "gear_channels": 18},
        "output": {"classes": CLASSES, "labels": list(aethon.LABELS), "background": 0},
        "mapping": list(aethon.MAPPING),
        "mean": mean.tolist(), "std": std.tolist(), "weights": w.tolist(), "logit_scale": scale,
    }
    payload = serialize(params)
    val_export, val_diff = check_export(payload, val_x, val_y, (design(val_x, mean, std) @ w) * scale)
    if val != val_export:
        raise RuntimeError("Scaling or export changed validation predictions")
    del val_x, val_y
    # Neither test labels nor test logits enter training or release selection.
    test_x, test_y = load(groups["test"])
    test_base = baseline(test_x, test_y)
    test, test_diff = check_export(payload, test_x, test_y, (design(test_x, mean, std) @ w) * scale)
    result = {
        "version": aethon.VERSION, "protocol": aethon.PROTOCOL,
        "labels": list(aethon.LABELS), "mapping": list(aethon.MAPPING),
        "cache_sha256": digest_cache(args.cache), "numpy_version": np.__version__,
        "images": SPLITS, "sample_counts": {k: n * PIXELS for k, n in SPLITS.items()},
        "baseline": {"description": "SegFormer-B2 clothes argmax, then ATR label merge",
                     "validation": val_base, "test": test_base},
        "selection_rule": {
            "split": "validation", "betas": BETAS, "alphas": ALPHAS,
            "objective": "Max foreground mIoU, then pixel accuracy, then first in grid order.",
            "foreground": "Classes 1..14. Pixel confusion summed by split. Skip zero-union classes only.",
        },
        "selection": {"beta": beta, "alpha": alpha, "validation": val, "test": test},
        "release_gate": gate, "calibration": calibration,
        "export": {"sha256": sha256(payload.encode("utf-8")).hexdigest(),
                   "validation": val_diff, "test": test_diff},
        "candidate_validation": trials,
        "notes": [
            "Two frozen encoders, train-only channel standardization, one 36-to-15 weighted ridge head.",
            "ATR may overlap the original SegFormer-B2 clothes pretraining data.",
            "Results describe sampled pixels, not dense masks or independent cosplay generalization.",
            "Baseline and locked test results were recomputed for verification. No test-based tuning.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "aethon-validation.json").write_text(serialize(result), encoding="utf-8", newline="\n")
    name = "aethon-adapter.json" if gate["accepted"] else "aethon-candidate.json"
    (args.output / name).write_text(payload, encoding="utf-8", newline="\n")
    print(serialize({k: result[k] for k in ("release_gate", "calibration", "export")}))
    print("Training complete.", name)


if __name__ == "__main__":
    main(args)
