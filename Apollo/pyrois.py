"""Optional Pyrois adapter. Apply to raw 19-channel Pyrois scores before paste_scores.

The module has no network access. Candidates require an explicit version per call.
Only uncertain boundaries inside a predicted face are eligible. The adapter
does not move eyeglass, hair, accessory or background labels at the 512 grid.
"""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

SCHEMA = "OysterLightLab/Pyrois/1"
BASE = "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16"
FILE = Path(__file__).resolve().parent / "assets" / "pyrois-adapter.json"
ACTIVE = (1, 2, 3, 4, 5, 10, 11, 12, 13)
PAIR = (0, 1, 1, 2, 2, 3, 4, 5, 6)
OUTSIDE = (0, 6, 7, 8, 9, 14, 15, 16, 17, 18)
NAMES = ("skin", "brow", "eye", "nose", "mouth", "upperLip", "lowerLip")
FEATURES = (
    *NAMES,
    "other",
    "glasses",
    "x",
    "y",
    "red",
    "green",
    "blue",
    "redDetail",
    "greenDetail",
    "blueDetail",
    "gradient",
)
WIDTH = len(FEATURES)
SLOPE = 2.25
LIMIT = 5.0
DIFFERENCE = 0.75
GLASS_MARGIN = 4.0
WEIGHT_SHA = None
EXPERIMENTS = {
    "1.0.0-rc.1": "9d0ce4e1ced528e4893d8474de8a022ee311f2f5d26bff6ba0fd004ac43f0983",
    "1.1.0-rc.1": "f1798c3d4ec349f54b50ae797e442bcb9d31f6cafc1e084d13cec43058e0dbc6",
}


def texture(rgb):
    """Same uint8 input and float32 OpenCV operations at fit and replay."""
    z = rgb.astype(np.float32)
    low = cv.GaussianBlur(z, (15, 15), 3)
    detail = np.clip((z - low) / 32, -3, 3)
    luma = cv.cvtColor(z, cv.COLOR_RGB2GRAY)
    grad = cv.magnitude(cv.Sobel(luma, -1, 1, 0), cv.Sobel(luma, -1, 0, 1))
    return np.concatenate((z / 127.5 - 1, detail, np.minimum(grad / 256, 3)[:, :, None]), 2)


def sparse(z, rgb):
    """Return flat editable locations, unmodified grouped scores and features."""
    base = z.reshape(19, -1)
    grouped = np.stack(
        (
            base[1],
            np.maximum(base[2], base[3]),
            np.maximum(base[4], base[5]),
            base[10],
            base[11],
            base[12],
            base[13],
        )
    )
    best = grouped.max(0)
    other = base[0].copy()
    for k in OUTSIDE[1:]:
        np.maximum(other, base[k], out=other)
    mask = (best - other > DIFFERENCE) & (best - base[6] > GLASS_MARGIN)
    mask &= (grouped >= best - LIMIT).sum(0) >= 2
    loc = np.flatnonzero(mask)
    rel = grouped[:, loc].T.copy()
    b = best[loc, None]
    x = np.concatenate(
        [
            np.clip((rel - b) / 4, -3, 0),
            np.clip((other[loc, None] - b) / 4, -3, 0),
            np.clip((base[6, loc, None] - b) / 4, -3, 0),
            (loc[:, None] % 512 + 0.5) / 256 - 1,
            (loc[:, None] // 512 + 0.5) / 256 - 1,
            texture(rgb).reshape(-1, 7)[loc],
        ],
        1,
    ).astype(np.float32)
    return loc, rel, x


def apply(z, loc, rel, delta):
    """Tie two brow and eye residuals. Preserve the winning score, not its class."""
    out = z.copy()
    if len(loc):
        shift = delta + (rel.max(1) - np.max(rel + delta, axis=1))[:, None]
        flat = out.reshape(19, -1)
        for channel, group in zip(ACTIVE, PAIR, strict=True):
            flat[channel, loc] += shift[:, group]
    return out


def compile_model(state, *, experimental=False):
    if not isinstance(state, dict) or state.get("schema") != SCHEMA or state.get("base") != BASE:
        return None
    if not experimental and (state.get("accepted") is not True or state.get("version") != "1.0.0"):
        return None
    if state.get("features") != list(FEATURES) or state.get("outputs") != list(NAMES):
        return None
    try:
        hidden = int(state["hidden"])
        if hidden not in (0, 32) or state["fraction"] not in (0.5, 1.0):
            return None
        arrays = {k: np.asarray(v, np.float32) for k, v in state["weights"].items()}
        expected = (
            {"W": (7, WIDTH), "b": (7,)}
            if not hidden
            else {"W": (hidden, WIDTH), "b": (hidden,), "V": (7, hidden), "c": (7,)}
        )
        if sorted(arrays) != sorted(expected) or any(
            arrays[k].shape != shape
            or not np.isfinite(arrays[k]).all()
            or np.max(abs(arrays[k])) > 100
            for k, shape in expected.items()
        ):
            return None
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None
    strength = float(state["fraction"]) * SLOPE

    def predict(x):
        y = x @ arrays["W"].T + arrays["b"]
        if hidden:
            a = y / (1 + np.exp(-np.clip(y, -50, 50)))
            y = a @ arrays["V"].T + arrays["c"]
        return strength * np.tanh(y)

    return predict


def load(*, experiment=None):
    """Keep experimental settings local to the caller. Never read image metadata."""
    if experiment is None:
        expected, path = WEIGHT_SHA, FILE
    elif isinstance(experiment, str) and experiment in EXPERIMENTS:
        expected = EXPERIMENTS[experiment]
        path = FILE.with_name(f"pyrois-{experiment}.json")
    else:
        return None
    if not expected:
        return None
    try:
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            return None
        state = json.loads(raw)
        if experiment is not None and (
            not isinstance(state, dict)
            or state.get("version") != experiment
            or state.get("accepted") is not False
        ):
            return None
        return compile_model(state, experimental=experiment is not None)
    except (OSError, UnicodeError, ValueError):
        return None


def refine(scores, square, *, experiment=None):
    """Return corrected float32 logits or None for an unchanged Apollo fallback."""
    if experiment is None and WEIGHT_SHA is None:
        return None
    if (
        not isinstance(scores, np.ndarray)
        or scores.ndim != 3
        or scores.shape != (19, 512, 512)
        or scores.dtype != np.float32
        or not scores.flags.c_contiguous
        or not np.isfinite(scores).all()
        or not isinstance(square, np.ndarray)
        or square.dtype != np.uint8
        or square.ndim != 3
        or square.shape[2] != 3
        or min(square.shape[:2]) < 2
    ):
        return None
    net = load(experiment=experiment)
    if net is None:
        return None
    rgb = cv.resize(square, (512, 512), interpolation=cv.INTER_LINEAR)
    loc, rel, x = sparse(scores, rgb)
    return apply(scores, loc, rel, net(x))
