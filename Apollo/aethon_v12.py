"""Bounded, offline NumPy inference for the sealed Aethon 1.2.0 residual."""

import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

VERSION = "aethon-1.2.0"
ASSET = Path(__file__).with_name("assets") / "aethon-v12.json"
FORMAT = "OysterLightLab/Apollo/AethonResidual/1"
PROTOCOL = "77c186e8d8fefa1847b9bb67119d17659a2b70a538463f4e0258d2a94ce9acab"
REFERENCE = "b9e29308132e797ec06aa15fc478ccc6cf0043bb7049d9d62444c69de7a986e6"
RELEASE = "5f0a724604dc3c9ecb701f16f073c16880168c32dd86ad1da6db98e30cd52e47"


def _read(path, size, expected):
    if not 0 < size < 1_000_000:
        raise ValueError("Unexpected Aethon model size")
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(payload).hexdigest() != expected:
        raise ValueError("Changed Aethon model")
    return payload


def _array(raw, shape):
    value = np.asarray(raw, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError("Malformed Aethon tensor")
    return value


def _decode(raw, inputs, labels, mapping):
    if not isinstance(raw, dict) or (
        raw.get("format") != FORMAT
        or raw.get("version") != VERSION
        or raw.get("reference") != REFERENCE
        or raw.get("protocol") != PROTOCOL
        or raw.get("input") != list(inputs)
        or raw.get("labels") != list(labels)
        or raw.get("mapping") != list(mapping)
        or raw.get("fraction") != 1
        or not isinstance(raw.get("heads"), list)
        or len(raw["heads"]) != 2
    ):
        raise ValueError("Incompatible Aethon residual")
    scale = _array(raw["scale"], ())
    if not 0 < scale <= 64:
        raise ValueError("Invalid scale")
    hidden = []
    for head, seed in zip(raw["heads"], (12073, 31079)):
        if not isinstance(head, dict) or head.get("seed") != seed or head.get("power") != 0:
            raise ValueError("Unexpected Aethon ensemble")
        hidden.append(
            (
                _array(head["mean"], (36,)),
                _array(head["std"], (36,)),
                _array(head["w1"], (36, 64)),
                _array(head["b1"], (64,)),
                _array(head["w2"], (64, 15)),
                _array(head["b2"], (15,)),
            )
        )
    first, last = hidden
    if (first[1] <= 0).any() or not all(np.array_equal(first[i], last[i]) for i in (0, 1)):
        raise ValueError("Mismatched Aethon normalization")
    # One joint hidden projection preserves both independent estimators.
    # Neither result is softmaxed before their mean is added to the baseline.
    return (
        first[0],
        first[1],
        np.column_stack([first[2], last[2]]),
        np.concatenate([first[3], last[3]]),
        np.vstack([first[4], last[4]]) * np.float32(0.5),
        (first[5] + last[5]) * np.float32(0.5),
        scale,
    )


@lru_cache(maxsize=1)
def _load(reference, reference_stat, path, asset_stat, inputs, labels, mapping):
    _read(reference, reference_stat[-1], REFERENCE)
    return _decode(json.loads(_read(path, asset_stat[-1], RELEASE)), inputs, labels, mapping)


def load(reference, info, inputs, labels, mapping):
    def stamp(v):
        return v.st_mtime_ns, v.st_ctime_ns, v.st_size

    return _load(reference, stamp(info), ASSET, stamp(ASSET.stat()), inputs, labels, mapping)


def project(rows, parameters):
    mean, std, weight, bias, output, offset, _ = parameters
    hidden = ((rows - mean) / std) @ weight
    hidden += bias
    denominator = np.empty_like(hidden)
    np.clip(hidden, -85, 85, out=denominator)
    np.negative(denominator, out=denominator)
    np.exp(denominator, out=denominator)
    denominator += 1
    hidden /= denominator
    return hidden @ output + offset
