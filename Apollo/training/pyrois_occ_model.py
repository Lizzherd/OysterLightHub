"""Fixed MobileNetV3 descriptors and an optional local contact-review classifier.

This experimental classifier is scoped to a small RGB crop of a detected
face. It never replaces a parser or estimates spatial ownership. No automatic
downloads, hidden environment switches or application-level integration.
"""

import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

VERSION = "1.2.0-occ.dev.4"
PRETRAINED = "mobilenet_v3_large-5c1a4163.pth"
WEIGHT = "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"
SCALES = ("context", "close", "both")
SCORES = ("binary", "maxTypes")
REG = (0.3, 3.0, 30.0)
WIDTH = 960
NOTE = (
    "面部附近可能有遮挡。请放大原片，检查手、服饰或道具与眼睛、嘴唇和面颊的前后关系。"
    "未确认前保留现有分区与明暗，不依据此提示自动涂亮或加阴影。"
)


def checked_model(folder, device):
    path = Path(folder) / PRETRAINED
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT:
            raise ValueError("Unexpected local ImageNet checkpoint")
    import torch
    import torchvision

    network = torchvision.models.mobilenet_v3_large(weights=None)
    state = torch.load(path, map_location="cpu", weights_only=True)
    network.load_state_dict(state, strict=True)
    return network.features.eval().requires_grad_(False).to(device)


def views(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.shape != (192, 192, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a native 192-square RGB photo")
    # Use a whole face crop and a closer centre crop. Reflection averaging is
    # for robustness to pose, never to infer a physical light direction.
    for src in [rgb, rgb[20:172, 20:172]]:
        x = cv.resize(src, (224, 224), interpolation=cv.INTER_LINEAR)
        yield x
        yield x[:, ::-1]


def describe(network, photos, device):
    import torch

    if not 1 <= len(photos) <= 3:
        raise ValueError("Bounded inference batch required")
    batch = np.stack([v for frame in photos for v in views(frame)])
    with torch.inference_mode():
        x = torch.from_numpy(batch).to(device, dtype=torch.float32) / 255.0
        mu = torch.tensor([0.485, 0.456, 0.406], device=device)
        sigma = torch.tensor([0.229, 0.224, 0.225], device=device)
        x = (x - mu) / sigma
        out = network(x.permute(0, 3, 1, 2)).mean((2, 3))
        pooled = out.reshape(len(photos), 2, 2, WIDTH).mean(2)
        return pooled.cpu().numpy().copy()


def input_view(x, scale):
    if scale not in SCALES or x.ndim != 3 or x.shape[1:] != (2, WIDTH) or not np.isfinite(x).all():
        raise ValueError("Invalid descriptor")
    return x.reshape(len(x), -1) if scale == "both" else x[:, SCALES.index(scale), :]


def normalized(x, mean, std):
    if (
        mean.shape != (x.shape[1],)
        or std.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Invalid training transform")
    z = np.clip((x.astype(np.float64) - mean) / std, -5.0, 5.0)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-10)


def apply(features, model):
    if model.get("version") != VERSION or model.get("kind") not in SCORES:
        raise ValueError("Unknown readout")
    raw = input_view(features, str(model["scale"]))
    x = normalized(raw, model["mean"], model["std"])
    w = model["weight"]
    if w.shape != (x.shape[1], 3) or not np.isfinite(w).all():
        raise ValueError("Bad parameters")
    result = x @ w
    return result[:, 0] if str(model["kind"]) == "binary" else result[:, 1:].max(axis=1)


def decision(features, model):
    if not np.isfinite(model["cutoff"]):
        raise ValueError("Bad cutoff")
    return apply(features, model) >= float(model["cutoff"])


def reminder(features, model, *, experiment=None):
    if experiment != VERSION or not isinstance(model, dict) or not isinstance(features, np.ndarray):
        return None
    if features.shape != (1, 2, WIDTH):
        return None
    try:
        active = decision(features, model)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None
    if not active[0]:
        return None
    return {"version": VERSION, "state": "review", "researchOnly": True, "note": NOTE}
