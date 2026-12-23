"""Offline, optional late fusion for the Apollo clothing branch only."""
from functools import lru_cache
import json
import os
from pathlib import Path
from threading import local

import numpy as np

try:
    if __package__:
        from . import aethon_v12 as _residual
    else:
        import aethon_v12 as _residual
except ImportError:
    _residual = None

# Keep the identifier of the original base and its training protocol stable.
# Call active_version() for the version actually used by the current worker.
VERSION = "aethon-1.0.0"
FORMAT = "OysterLightLab/Apollo/AethonAdapter/1"
PROTOCOL = "ATR-fusion/v1"
LABELS = tuple("背景 帽子 头发 眼镜 上衣 半身裙 裤子 连衣裙 腰带 鞋 面部 腿 手臂 包袋 围巾".split())
MAPPING = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11, 11, 12, 12, 13, 14)
INPUTS = ("FASHN-mirror-mean", "SegFormer-B2-clothes")
_ASSET = Path(__file__).with_name("assets") / "aethon-adapter.json"
_errors = (OSError, TypeError, KeyError, ValueError, ArithmeticError, MemoryError, RecursionError)
_worker = local()


def _decode(raw):
    """Accept only a compatible release, with explicit input and output order."""
    if not isinstance(raw, dict) or (
        raw.get("format") != FORMAT or raw.get("version") != VERSION
        or raw.get("protocol") != PROTOCOL or raw.get("mapping") != list(MAPPING)
        or raw.get("input") != {"order": list(INPUTS), "body_channels": 18, "gear_channels": 18}
        or raw.get("output") != {"classes": len(LABELS), "labels": list(LABELS), "background": 0}
    ):
        raise ValueError("Incompatible Aethon adapter")
    mean = np.asarray(raw["mean"], dtype=np.float32)
    std = np.asarray(raw["std"], dtype=np.float32)
    weights = np.asarray(raw["weights"], dtype=np.float32)
    scale = np.float32(raw["logit_scale"])
    if (mean.shape != (36,) or std.shape != (36,) or weights.shape != (37, len(LABELS))
            or scale.ndim != 0 or not (0 < scale <= 64)
            or not all(np.isfinite(t).all() for t in (mean, std, weights)) or (std <= 0).any()):
        raise ValueError("Malformed Aethon parameters")
    return mean, std, weights, scale


@lru_cache(maxsize=1)
def _load(path, timestamp, size):
    # The stat-based key keeps the cached adapter fresh on local upgrades.
    if not 0 < size < 1_000_000:
        raise ValueError("Unexpected Aethon file size")
    return _decode(json.loads(path.read_text(encoding="utf-8")))


def _models():
    info = _ASSET.stat()
    base = _load(_ASSET, info.st_mtime_ns, info.st_size)
    if _residual is None or os.environ.get("OYSTER_AETHON_VERSION", "").strip() in ("1.0.0", VERSION):
        return base, None
    try:
        correction = _residual.load(_ASSET, info, INPUTS, LABELS, MAPPING)
    except _errors:
        correction = None
    return base, correction


def active_version():
    """Report the selected adapter, or None if the original parser is required."""
    try:
        _, correction = _models()
    except _errors:
        return None
    if correction is not None and getattr(_worker, "failed", None) is not correction:
        return _residual.VERSION
    return VERSION


def _apply(body, gear, parameters, correction=None):
    mean, std, weights, scale = parameters
    h, w = body.shape[1:]
    result = np.empty((len(LABELS), h, w), dtype=np.float32)
    # Limit scratch storage to a strip. Keep the FASHN inputs untouched.
    rows = max(1, 32768 // w)
    for start in range(0, h, rows):
        end = min(start + rows, h)
        count = (end - start) * w
        z = np.empty((count, 37), dtype=np.float32)
        z[:, :18] = body[:, start:end].reshape(18, count).T
        z[:, 18:36] = gear[:, start:end].reshape(18, count).T
        # The correction uses pre-softmax raw inputs, before base normalization.
        if correction is not None:
            extra = _residual.project(z[:, :36], correction)
        z[:, :36] -= mean
        z[:, :36] /= std
        z[:, 36] = 1
        scores = z @ weights
        scores *= scale
        if correction is not None:
            scores += extra
            scores *= correction[-1]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite Aethon scores")
        result[:, start:end] = scores.T.reshape(len(LABELS), end - start, w)
    return result


def fuse(body_logits, gear_logits):
    """Return float32 logits [15,H,W] or None to retain the original parser.

    Input order is FASHN (mirror-averaged) then SegFormer-B2 clothes.
    Pass the raw [18,H,W] arrays at equal resolution, before softmax.
    Neither the body mask nor the face or hand branches are modified.
    """
    try:
        body, gear = np.asarray(body_logits), np.asarray(gear_logits)
        if (body.ndim != 3 or body.shape[0] != 18 or min(body.shape) <= 0
                or gear.shape != body.shape or body.dtype.kind != "f" or gear.dtype.kind != "f"):
            return None
        if not np.isfinite(body).all() or not np.isfinite(gear).all():
            return None
        model, correction = _models()
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            if correction is not None:
                try:
                    output = _apply(body, gear, model, correction)
                    _worker.failed = None
                    return output
                except _errors:
                    _worker.failed = correction
            return _apply(body, gear, model)
    except _errors:
        return None


__all__ = ["fuse", "active_version", "LABELS", "MAPPING", "VERSION"]
