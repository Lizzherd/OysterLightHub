"""Reliability of a visible *region* material under the OpenSurfaces protocol.

This component scores the reported material only. It cannot relabel pixels,
expand masks, assign a material to a person or remove a semantic conflict.
Use a locked study file for evaluation. Nothing is activated by import.
"""

import math

FORMAT = "OysterLightLab/Apollo/Phlegon-region/1"
CONTEXT = (
    "instance",
    "share",
    "sceneConfidence",
    "area",
    "median",
    "span",
    "estimatedArea",
    "score:share",
    "score:scene",
    "score:instance",
)
MODES = ("pooled", "class", "context", "interactions")


def logit(score):
    p = min(0.995, max(0.005, float(score)))
    return math.log(p / (1.0 - p))


def features(item, mode):
    """Only observable viewer fields, without pixels or annotation coverage."""
    if mode not in MODES:
        raise ValueError("Unknown material calibration model")
    score = logit(item["confidence"])
    result = {"bias": 1.0, "score": (score - 1.2) / 1.5}
    if mode == "pooled":
        return result
    key = item["key"]
    result["m/" + key] = 1.0
    if mode == "class":
        return result
    lo, mid, hi = item["luma"]
    x = item["share"]
    size = math.log1p(max(0, item["coverage"]) * 4)
    kind = float(item["kind"] == "instance")
    a, b = (x - 0.5) * 2, (item["score"] - 0.75) * 3
    values = (
        kind,
        a,
        b,
        (size - 2) / 2,
        (mid - 128) / 100,
        (hi - lo - 100) / 90,
        (math.log1p(item["coverage"] * x * 4) - 1.5) / 2,
        result["score"] * a,
        result["score"] * b,
        result["score"] * kind,
    )
    result.update(zip(CONTEXT, values, strict=True))
    if mode == "interactions":
        result["slope/" + key] = result["score"]
        result["share/" + key] = a
        result["o/" + item["label"]] = 1.0
        result["pair/" + key + "/" + item["label"]] = 1.0
    return result


def score(item, model):
    raw = item["confidence"]
    if (
        item.get("conflict", False)
        or item["kind"] not in ("scene", "instance")
        or item["key"] not in model["keys"]
        or item["share"] < 0.07
    ):
        return raw
    if model["format"] != FORMAT:
        raise ValueError("Wrong Phlegon format")
    vec = features(item, model["mode"])
    p = logit(raw) + sum(val * model["weights"].get(k, 0.0) for k, val in vec.items())
    pred = 1.0 / (1.0 + math.exp(-min(20.0, max(-20.0, p))))
    cap = model["maxChange"]
    return round(min(raw + cap, max(raw - cap, pred)), 3)
