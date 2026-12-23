"""Optional Eous 1.0.0 scene refinement. No training data or PyTorch needed.

The study and the live worker share identical image transformations, sparse
features and numerical prediction code. Runtime reads one pinned JSON asset.
"""

import json
import os
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np
from registry import REGISTRY

VERSION = "1.0.0-linear"
ASSET = Path(__file__).with_name("assets") / "eous-1.0.0-linear.json"
RELEASE = "edb3cc576f0dc7f0888de09ae75dc154f0f90a471240cfa058c3b89a214dace9"
PROTOCOL = "0999bf98dae64ba91ed903c996e978ef22dfbbae3c4aa30ca8a6befde1135856"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load():
    """Validate pinned, offline weights against the active scene model registry."""
    require(0 < ASSET.stat().st_size < 16384, "Unexpected Eous asset size")
    raw = ASSET.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == RELEASE, "Unexpected Eous asset")
    weights = json.loads(raw)
    require(
        weights["format"] == "OysterLightLab/Apollo/Eous/1"
        and weights["version"] == VERSION
        and weights["kind"] == "linear"
        and weights["planDigest"] == PROTOCOL
        and weights["baseSha256"] == REGISTRY["ade2"]["sha256"]
        and weights["terms"] == TERMS
        and weights["threshold"] == 0.65,
        "Eous release mismatch",
    )
    (layer,) = weights["weights"]
    require(layer["silu"] is False, "Unexpected activation")
    for value, shape in [
        (weights["center"], (35,)),
        (weights["scale"], (35,)),
        (layer["weight"], (1, 35)),
        (layer["bias"], (1,)),
    ]:
        arr = np.asarray(value, np.float32)
        require(arr.shape == shape and np.isfinite(arr).all(), "Invalid Eous weights")
    require(min(weights["scale"]) > 0, "Invalid normalization scale")
    return weights


BASE = [
    "score_original",
    "score_context",
    "score_gap",
    "logit_original",
    "logit_context",
    "flip_original",
    "flip_context",
    "tile_original",
    "tile_context",
    "flip_tile_agree",
    "distance_to_crop_seam",
    "vertical",
    "horizontal_edge_distance",
]
NEIGHBOUR = [
    "support_original",
    "support_context",
    "other",
    "colour_original",
    "colour_context",
    "relative_colour_original",
    "mean_contrast",
    "confidence_original",
    "confidence_context",
    "averaged_original",
    "averaged_context",
]
TERMS = BASE + [f"{scale}_{k}" for scale in ("near", "far") for k in NEIGHBOUR]
OFFSETS = ((1, 0), (0, 1), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def sparse(rgb, views, where):
    a, p, b, q = (views[k] for k in ("a", "p", "b", "q"))
    h, w = a.shape
    y, x = np.unravel_index(where, a.shape)
    v = (x + 0.5) / w
    u = (y + 0.5) / h
    old, new, ca, cb = a[y, x], b[y, x], p[y, x], q[y, x]

    def logit(s):
        z = np.clip(s, 0.0001, 0.9999)
        return np.log(z / (1 - z)) * 0.2

    axis = (np.minimum(191, (u * 192).astype(int)), np.minimum(191, (v * 192).astype(int)))
    f, l = views["f"][axis], views["l"][axis]
    margin = np.minimum(
        np.minimum(abs(u - 1 / 3), abs(u - 2 / 3)), np.minimum(abs(v - 1 / 3), abs(v - 2 / 3))
    )
    cols = [
        ca,
        cb,
        cb - ca,
        logit(ca),
        logit(cb),
        f == old,
        f == new,
        l == old,
        l == new,
        f == l,
        3 * margin,
        u,
        np.minimum(v, 1 - v) * 2,
    ]
    ref = rgb[y, x].astype(np.int16)
    for radius in [max(1, round(min(w, h) / 255)), max(3, round(min(w, h) / 62))]:
        stats = np.zeros((10, len(where)), np.float32)
        for dy, dx in OFFSETS:
            pos = (np.clip(y + dy * radius, 0, h - 1), np.clip(x + dx * radius, 0, w - 1))
            delta = np.max(np.abs(rgb[pos] - ref), axis=1).astype(np.float32)
            colour = 1 / (1 + (delta / 18) ** 2)
            stats[5] += np.minimum(delta / 100, 1)
            for labels, confidence in [(a, p), (b, q)]:
                c, prob = labels[pos], confidence[pos]
                first, second = c == old, c == new
                stats[0] += first
                stats[1] += second
                stats[2] += ~(first | second)
                stats[3] += colour * first
                stats[4] += colour * second
                stats[6] += first * prob
                stats[7] += second * prob
            stats[8] += p[pos]
            stats[9] += q[pos]
        r, s, t, d, e, z, o, n, g, j = stats
        cols.extend(
            [
                r / 16,
                s / 16,
                t / 16,
                d / 16,
                e / 16,
                (d + 0.1) / (d + e + 0.2),
                z / 8,
                o / 16,
                n / 16,
                g / 8,
                j / 8,
            ]
        )
    matrix = np.asarray(cols, np.float32).T.copy()
    require(matrix.shape == (len(where), len(TERMS)) and np.isfinite(matrix).all(), "Invalid features")
    return matrix


def positions(views):
    a, b = views["a"], views["b"]
    return np.flatnonzero((a != b) & (a != 12) & (b != 12))


def gate(data, x):
    require(x.ndim == 2 and x.shape[1] == len(TERMS) and data["terms"] == TERMS, "Feature mismatch")

    def f(v):
        return np.asarray(v, np.float32)

    z = (x - f(data["center"])) / f(data["scale"])
    z = np.clip(z, -6, 6)
    for layer in data["weights"]:
        z = z @ f(layer["weight"]).T + f(layer["bias"])
        if layer["silu"]:
            z = z / (1 + np.exp(-np.clip(z, -60, 60)))
    require(np.isfinite(z).all() and z.shape == (len(x), 1), "Incorrect gate output")
    return 1 / (1 + np.exp(-np.clip(z[:, 0], -60, 60)))


def alternate(net, rgb):
    from inference import paste_scores

    h, w = rgb.shape[:2]
    flipped = net.run("ade2", np.ascontiguousarray(rgb[:, ::-1]), (512, 512))[0][:, :, ::-1]
    require(flipped.shape == (150, 128, 128), "Incorrect SegFormer B2 dimensions")
    flipped = np.stack([cv.resize(a, (192, 192)) for a in flipped])
    # Four corners share an overlap 64 grid cells wide. Complementary
    # half-cosine weights sum to one, including at the image perimeter.
    y, x = round(h * 2 / 3), round(w * 2 / 3)
    local = np.zeros_like(flipped)
    ramp = (np.arange(64, dtype=np.float32) + 0.5) / 64
    base = np.concatenate([np.ones(64, np.float32), 0.5 + 0.5 * np.cos(np.pi * ramp)])
    for j in (0, 1):
        for i in (0, 1):
            u, v = i * (w - x), j * (h - y)
            tile = rgb[v : v + y, u : u + x]
            logits = net.run("ade2", tile, (512, 512))[0]
            require(logits.shape == (150, 128, 128), "Incorrect local SegFormer B2 dimensions")
            weights = base[:: 1 - 2 * j, None] * base[None, :: 1 - 2 * i]
            local[:, 64 * j : 64 * j + 128, 64 * i : 64 * i + 128] += logits * weights
    require(np.isfinite(local).all() and np.isfinite(flipped).all(), "Invalid logits")
    mixed = (flipped + local) * 0.5
    return (
        *paste_scores(mixed, w, h),
        flipped.argmax(0).astype(np.uint8),
        local.argmax(0).astype(np.uint8),
    )


def supported(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        return False
    short, long = sorted(rgb.shape[:2])
    return 192 <= short <= 550 and long <= 785 and long <= 3.5 * short


def valid_pair(pair, shape):
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return False
    labels, scores = pair
    return (
        isinstance(labels, np.ndarray)
        and isinstance(scores, np.ndarray)
        and labels.shape == scores.shape == shape
        and labels.dtype == np.uint8
        and scores.dtype == np.float32
        and labels.max() < 150
        and np.isfinite(scores).all()
        and scores.min() >= 0
        and scores.max() <= 1
    )


def refine(net, rgb, base, *, full_frame=True):
    """Return native labels and confidence or the exact original pair on fallback.

    Only a caller with a complete image can opt in. A model reporting adapters
    disabled, a baseline run, or a frame outside the audited size range always
    leaves both arrays intact. Never call Models.scene recursively.
    """
    status = {"enabled": False, "version": VERSION, "reason": "disabled", "changedPixels": 0}
    net.eous_report = status
    if os.environ.get("OYSTER_EOUS_ADAPTER") != "1":
        return base
    if not getattr(net, "adapters", False) or os.environ.get("OYSTER_APOLLO_BASELINE") == "1":
        status["reason"] = "baseline"
        return base
    if not full_frame:
        status["reason"] = "tile"
        return base
    if not supported(rgb):
        status["reason"] = "unsupported-input"
        return base
    if not valid_pair(base, rgb.shape[:2]):
        status["reason"] = "invalid-base"
        return base
    stage = "asset-unavailable"
    try:
        weights = load()
        stage = "alternate-failed"
        b, q, f, l = alternate(net, rgb)
        require(valid_pair((b, q), rgb.shape[:2]), "Bad alternate")
        require(
            all(v.shape == (192, 192) and v.dtype == np.uint8 and v.max() < 150 for v in (f, l)),
            "Bad support map",
        )
        stage = "selection-failed"
        a, p = base
        views = {"a": a, "p": p, "b": b, "q": q, "f": f, "l": l}
        loc = positions(views)
        take = loc[gate(weights, sparse(rgb, views, loc)) >= weights["threshold"]]
        output = base
        if take.size:
            labels, scores = a.copy(), p.copy()
            labels.flat[take] = b.flat[take]
            scores.flat[take] = q.flat[take]
            require(np.array_equal(labels == 12, a == 12), "Person changed")
            output = labels, scores
        status.update(enabled=True, reason="applied", changedPixels=int(take.size))
        return output
    except Exception as exc:  # noqa: BLE001 - optional provider errors are backend specific
        # Inference backends raise different runtime-specific exceptions. Keep
        # the base result and expose a short status without paths or input data.
        status.update(reason=stage, errorType=type(exc).__name__)
        return base
