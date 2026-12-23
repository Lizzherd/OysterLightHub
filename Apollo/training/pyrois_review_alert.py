"""Text-only review candidates for a frozen research capture.

Only the explicitly selected reminder is suitable for a test prompt. No
coordinates, masks, class assertions, scores or paint settings are exported.
An empty result carries no claim that the face is free of occluders.
"""

import cv2 as cv
import numpy as np
import pyrois_guard as guard
import pyrois_prop as prop

VERSION = "1.2.0-review.dev.3"
DEVICES = "ade2,clothes,face,human,locator,material,objects"
MODES = ("hand", "contact", "convergent", "broad", "guard", "linked")
NOTE = (
    "面部附近可能有手指、手套或道具与受光范围交叠。先放大原图，核对面颊、眼睛与嘴唇前方的轮廓和遮挡层次。"
    "未确认前保留原有明暗，不据此修改分区、自动加亮或添加阴影。"
)


def geometry(view):
    """Approximate inner facial area. This is a sampling region only."""
    u, v, _ = prop.layout(view)
    cx, cy, w, h, _ = view["det"]
    ellipse = (u / 0.39) ** 2 + ((v - 0.04) / 0.42) ** 2
    points = view["points"]
    if points.shape == (5, 2) and np.isfinite(points).all():
        a, b, n, c, d = points
        distance = np.linalg.norm(b - a)
        if (
            0.23 * w <= distance <= 0.75 * w
            and a[0] < b[0]
            and abs(n[0] - cx) < 0.42 * w
            and abs(n[1] - cy) < 0.45 * h
        ):
            lat = (b - a) / distance
            down = np.array([-lat[1], lat[0]])
            eyes = (a + b) / 2
            span = np.dot((c + d) / 2 - eyes, down)
            if 0.22 * h <= span <= 0.65 * h:
                center = eyes + 0.51 * span * down
                xx, yy = u * w + cx - center[0], v * h + cy - center[1]
                dx, dy = xx * lat[0] + yy * lat[1], xx * down[0] + yy * down[1]
                rx = np.clip(0.9 * distance, 0.32 * w, 0.43 * w)
                ry = np.clip(1.16 * span, 0.34 * h, 0.45 * h)
                ellipse = (dx / rx) ** 2 + (dy / ry) ** 2
    return ellipse <= 1, ellipse <= 0.54


def validate(rgb, v):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Expected opaque RGB")
    if max(rgb.shape[:2]) > 1024 or min(rgb.shape[:2]) < 20 or not isinstance(v, dict):
        raise ValueError("Wrong preview")
    if (
        not v.get("matched")
        or str(v.get("aethon")) != "aethon-1.2.0"
        or str(v.get("devices")) != DEVICES
        or not guard.valid(v)
    ):
        raise ValueError("Incomplete capture")
    roi = v["window"]
    if roi.shape != (4,) or roi.dtype.kind not in ("i", "u"):
        raise ValueError("Invalid window")
    x, y, right, bottom = map(int, roi)
    if not (0 <= x < right <= rgb.shape[1] and 0 <= y < bottom <= rgb.shape[0]):
        raise ValueError("Misplaced window")
    if v["det"].shape != (5,) or not np.isfinite(v["det"]).all():
        raise ValueError("Invalid detector")
    cx, cy, w, h, confidence = v["det"]
    if not (x <= cx < right and y <= cy < bottom and w >= 48 and h > 20 and confidence <= 1.0001):
        raise ValueError("Misplaced face")
    fingers = v["fingers"]
    if fingers.shape != v["merged"].shape or fingers.dtype != np.bool_:
        raise ValueError("Missing finger trace")


def decisions(rgb, v):
    """Compare fixed, training-only hypotheses on the same available frame."""
    validate(rgb, v)
    core, center = geometry(v)
    merged = v["merged"]
    person = v["samePerson"]
    tissue = (merged >= 1) & (merged <= 7) & person
    if (tissue & core).sum() < 25:
        return None
    area = int(core.sum())
    minimum = max(5, round(0.002 * area))
    body, gear = v["body"], v["gear"]
    bc, gc = v["bodyConfidence"], v["gearConfidence"]
    fingers = v["fingers"]
    glasses = (body == 11) | (gear == 3) | (v["face"] == 9) | (merged == 9)
    hair = (body == 2) | (gear == 2)
    face_scope = (body == 1) | (gear == 11) | tissue
    # For hands use explicit parser agreement or a finger trace near a
    # separately detected arm. Proximity outside the core is insufficient.
    limb = np.isin(body, (12, 13)) & (bc > 0.50)
    sleeve = np.isin(gear, (14, 15)) & (gc > 0.55)
    contact = limb | sleeve
    bridge = guard.components(contact, contact & core, contact & ~core, minimum)
    supported = bridge & ((limb & sleeve) | ((body == 13) & (bc > 0.82)))
    radius = max(1, round(np.sqrt(area) * 0.05))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    nearby = cv.dilate(contact.astype(np.uint8), kernel).astype(bool)
    tip = fingers & nearby
    # Both parsers should support an intrusion. Do not treat hair or clear
    # lenses as an opaque object. A dark or bright pixel alone is irrelevant.
    first = np.isin(body, (0, 3, 4, 5, 6, 7, 8, 9, 10, 17)) & (bc > 0.53)
    second = np.isin(gear, (0, 1, 4, 5, 6, 7, 8, 9, 10, 16, 17)) & (gc > 0.53)
    seed = (first | second) & ~hair & ~glasses
    doubled = seed & first & second
    connected = guard.components(seed, doubled & core, seed & ~core, minimum)
    item = connected & doubled
    prior = guard.propose(v, experiment=guard.VERSION, mode="corroborated", fingers=fingers)
    linked = prop.propose(prop.evidence(v, rgb), None, mode="linked", experiment=prop.VERSION)
    if prior is None or linked is None:
        return None
    eligible = (~glasses) & (~hair)

    def enough(mask, ratio):
        return int((mask & core).sum()) >= max(3, round(area * ratio))

    hand = enough(supported, 0.003) or enough(tip, 0.001)
    prop_contact = enough(item, 0.008) or enough(item & center, 0.003)
    projected = enough(fingers & face_scope, 0.006)
    old = enough((prior > 0) & eligible, 0.002)
    linked_alarm = enough(linked & eligible, 0.003)
    direct = hand or prop_contact
    both = direct or old or projected
    broad = both or linked_alarm or enough(doubled & center, 0.002) or enough(bridge & tip, 0.0005)
    return {
        "hand": hand,
        "contact": direct,
        "convergent": both,
        "broad": broad,
        "guard": old,
        "linked": old or linked_alarm,
    }


def reminder(rgb, view, *, experiment=None, mode=None):
    if experiment != VERSION or mode not in MODES:
        return None
    try:
        choices = decisions(rgb, view)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, cv.error):
        return None
    if not choices or not choices[mode]:
        return None
    return {"version": VERSION, "state": "review", "researchOnly": True, "note": NOTE}
