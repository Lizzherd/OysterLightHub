"""Opaque accessory review candidates. No application hooks or automatic edits.

Use only with private development weights. All geometry is in the cached
overview frame. Scores summarize detector disagreement. They do not estimate
the probability of a foreground prop or the location of a light source.
"""

import cv2 as cv
import numpy as np
import pyrois_guard as guard

VERSION = "1.2.0-prop.dev.2"
# The same six selectors are checked on the old 59 images and 24 labelled
# controls. None can be changed after freezing the development results.
MODES = ("linked", "agreement", "score60", "score75", "linked60", "linked75")
NAMES = (
    "bodyNonFace",
    "gearNonFace",
    "bodyConflicts",
    "gearConflicts",
    "bodyObject",
    "gearObject",
    "anchor",
    "disagreeLocal",
    "confidenceBody",
    "confidenceGear",
    "notSkin",
    "weakFace",
    "nonSkinChroma",
    "backgroundBoth",
    "clothBoth",
    "bodyHair",
    "gearHair",
    "vertical",
    "core",
    "redGreenDistance",
    "redBlueDistance",
    "lightnessDistance",
    "faceInterior",
)
W = len(NAMES)


def layout(view):
    x, y, x1, y1 = view["window"].tolist()
    cx, cy, w, h, confidence = view["det"].tolist()
    if (x1 - x, y1 - y) != view["merged"].shape[::-1] or not (
        np.isfinite([cx, cy, w, h, confidence]).all() and min(w, h) > 20 and confidence > 0.60
    ):
        raise ValueError("Unmatched face frame")
    yy, xx = np.ogrid[y:y1, x:x1]
    u = (xx + 0.5 - cx) / w
    v = (yy + 0.5 - cy) / h
    points = view["points"]
    valid = points.shape == (5, 2) and np.isfinite(points).all()
    if valid:
        a, b, n, c, d = points
        distance = np.linalg.norm(b - a)
        valid = (
            0.23 * w <= distance <= 0.75 * w
            and a[0] < b[0]
            and abs(n[0] - cx) < 0.42 * w
            and abs(n[1] - cy) < 0.45 * h
            and np.maximum(abs(a - [cx, cy]), abs(b - [cx, cy])).max() < 0.68 * max(w, h)
        )
    if valid:
        # Use the eye-line footprint independently of the semantic eye class.
        basis = (b - a) / distance
        normal = np.array([-basis[1], basis[0]])

        def at(p):
            dx, dy = xx + 0.5 - p[0], yy + 0.5 - p[1]
            return dx * basis[0] + dy * basis[1], dx * normal[0] + dy * normal[1]

        ey, ev = at((a + b) * 0.5)
        eyes = (abs(ey) < 0.96 * distance) & (abs(ev) < 0.30 * distance)
        lx, ly = at((c + d) * 0.5)
        lips = (abs(lx) < max(0.45 * distance, 0.72 * np.linalg.norm(c - d))) & (
            abs(ly) < 0.16 * distance
        )
    else:
        eyes = (abs(u) < 0.54) & (v < 0.12)
        lips = (abs(u) < 0.24) & (v > 0.15) & (v < 0.44)
    return u, v, eyes | lips


def evidence(view, rgb):
    if not guard.valid(view):
        raise ValueError("Unmatched predictions")
    u, v, protected = layout(view)
    x, y, x1, y1 = map(int, view["window"])
    frame = rgb[y:y1, x:x1]
    merged = view["merged"]
    if frame.shape != (merged.shape + (3,)) or frame.dtype != np.uint8:
        raise ValueError("Wrong preview")
    face = view["face"]
    body, gear = view["body"], view["gear"]
    bc, gc, fc = [view[k + "Confidence"] for k in ("body", "gear", "face")]
    person = view["samePerson"]
    tissue = (merged >= 1) & (merged <= 7) & person
    radius = max(1, round(min(merged.shape) * 0.012))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    exc = np.isin(merged, [2, 3, 4, 5, 6, 7]) | np.isin(face, [2, 3, 4, 5, 6, 7])
    protect = cv.dilate(exc.astype(np.uint8), kernel).astype(bool) | protected
    on_face = (merged == 1) & person
    body_foreign = body != 1
    gear_foreign = gear != 11
    bc_ok = body_foreign & (bc >= 0.53)
    gc_ok = gear_foreign & (gc >= 0.53)
    agreement = bc_ok & gc_ok
    body_item = np.isin(body, (0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17))
    gear_item = np.isin(gear, (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17))
    # Require credible non-face evidence and a connected component.
    seed = (body_item & bc_ok) | (gear_item & gc_ok)
    minimum = max(5, round(min(merged.shape) ** 2 * 0.00065))
    anchor = guard.components(seed, seed & agreement, seed & ~tissue, minimum)
    local = cv.blur(agreement.astype(np.float32), (4 * radius + 1,) * 2)
    domain = on_face
    ys, xs = np.nonzero(domain)
    active = (seed & ~protect)[domain]
    pixels = frame[domain].astype(np.float32)
    if not len(pixels):
        return {"area": 0}
    reference = domain & (body == 1) & (gear == 11) & (fc > 0.65) & (bc > 0.6) & (gc > 0.6)
    center = (
        np.median(frame[reference].astype(np.float32), axis=0)
        if reference.sum() >= 18
        else np.median(pixels, axis=0)
    )
    r, g, b = (pixels - center).T
    d_rg = np.minimum(np.abs(r - g) / 70, 1.0)
    d_rb = np.minimum(np.abs(r - b) / 95, 1.0)
    d_luma = np.minimum(np.abs(0.2126 * r + 0.7152 * g + 0.0722 * b) / 115, 1.0)
    cols = [
        z[domain]
        for z in (
            body_foreign,
            gear_foreign,
            bc_ok,
            gc_ok,
            body_item,
            gear_item,
            anchor,
            local,
            bc * body_foreign,
            gc * gear_foreign,
            face != 1,
            1 - fc,
        )
    ]
    cols.extend(
        [
            np.maximum(d_rg, d_rb),
            ((body == 0) & (gear == 0))[domain],
            (np.isin(body, (3, 4, 5, 6)) & np.isin(gear, (4, 5, 6, 7)))[domain],
            (body == 2)[domain],
            (gear == 2)[domain],
            (np.broadcast_to(v, merged.shape)[domain] + 0.5).clip(0, 1),
            (np.broadcast_to(np.abs(u), merged.shape)[domain] < 0.38),
            d_rg,
            d_rb,
            d_luma,
            cv.blur(domain.astype(np.float32), (6 * radius + 1,) * 2)[domain],
        ]
    )
    X = np.column_stack(cols).astype(np.float32)
    if X.shape != (len(ys), W) or not np.isfinite(X).all():
        raise ValueError("Invalid evidence")
    return {
        "area": int(tissue.sum()),
        "shape": merged.shape,
        "ys": ys,
        "xs": xs,
        "features": X,
        "active": active,
        "agreement": agreement[domain],
        "anchor": anchor[domain],
        "minimum": minimum,
        "protect": protect,
    }


def decision(inputs, params, mode):
    if mode == "linked":
        return inputs["agreement"] & inputs["anchor"]
    if mode == "agreement":
        return inputs["agreement"]
    threshold = 0.60 if mode.endswith("60") else 0.75
    w = np.asarray(params["coef"], np.float64)
    if w.shape != (W,) or not np.isfinite(w).all() or not np.isfinite(params["intercept"]):
        raise ValueError("Invalid coefficient")
    z = inputs["features"] @ w + params["intercept"]
    return (z >= np.log(threshold / (1 - threshold))) & (
        inputs["anchor"] if mode.startswith("linked") else inputs["anchor"] | inputs["agreement"]
    )


def propose(inputs, params, *, mode=None, experiment=None):
    if experiment != VERSION or mode not in MODES or not inputs or inputs.get("area", 0) < 25:
        return None
    out = np.zeros(inputs["shape"], bool)
    keep = inputs["active"] & decision(inputs, params, mode)
    out[inputs["ys"], inputs["xs"]] = keep
    if not out.any():
        return out
    _, labels, stats, _ = cv.connectedComponentsWithStats(out.astype(np.uint8), 8)
    large = stats[:, cv.CC_STAT_AREA] >= inputs["minimum"]
    large[0] = False
    out = large[labels]
    if np.any(out & inputs["protect"]):
        raise ValueError("Unexpected interference")
    if out.sum() > 0.22 * inputs["area"]:
        return np.zeros_like(out)
    return out
