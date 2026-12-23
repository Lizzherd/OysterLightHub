"""Optional, read-only guard for conflicting Apollo face and hand masks.

Input labels follow the native Pyrois review grid, not viewer label IDs.
Return a proposal of facial pixels to *review before painting*. The proposal
neither assigns a new semantic label nor changes the caller's map. Nothing
here is enabled in Apollo or LightPaint. Scores are uncertainty indicators,
not calibrated probabilities or ordering in depth.
"""

import cv2 as cv
import numpy as np

VERSION = "1.2.0-guard.dev.1"
MODES = ("hands", "consensus", "accessories", "contact", "corroborated")
KINDS = (
    "未知",
    "面部",
    "眼睛",
    "眉毛",
    "鼻子",
    "口腔",
    "上唇",
    "下唇",
    "头发",
    "眼镜",
    "帽子",
    "手",
    "手臂",
    "首饰",
    "其他",
)
REASONS = {
    "none": 0,
    "hand": 1,
    "glasses": 2,
    "headpiece": 3,
    "accessory": 4,
    "fingers": 5,
    "arm": 6,
}


def components(mask, core, anchor, minimum):
    # Require coherent support outside the area labelled as facial tissue.
    count, ids, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    support = np.bincount(ids[core], minlength=count)
    attached = np.bincount(ids[anchor], minlength=count)
    keep = (
        (stats[:, cv.CC_STAT_AREA] >= minimum)
        & (support >= minimum * 0.3)
        & (attached >= minimum * 0.25)
    )
    keep[0] = False
    return keep[ids]


def valid(view):
    shape = view["merged"].shape
    if len(shape) != 2 or min(shape) < 20 or max(shape) > 2048:
        return False
    for key, n in [("body", 18), ("gear", 18), ("face", len(KINDS)), ("merged", len(KINDS))]:
        array = view[key]
        if array.shape != shape or array.dtype != np.uint8 or np.max(array) >= n:
            return False
    if view["samePerson"].shape != shape or view["samePerson"].dtype != np.bool_:
        return False
    for key in ("bodyConfidence", "gearConfidence", "faceConfidence"):
        arr = view[key]
        if (
            arr.shape != shape
            or arr.dtype != np.float32
            or not np.isfinite(arr).all()
            or arr.min() < 0
            or arr.max() > 1.0001
        ):
            return False
    return True


def propose(view, *, experiment=None, mode=None, fingers=None):
    if experiment != VERSION or mode not in MODES:
        return None
    try:
        if not valid(view):
            return None
    except (TypeError, KeyError, ValueError, AttributeError):
        return None
    merged = view["merged"]
    belong = view["samePerson"]
    body, bc = view["body"], view["bodyConfidence"]
    gear, gc = view["gear"], view["gearConfidence"]
    score = view["faceConfidence"]
    area = (merged > 0) & (merged <= 7) & belong
    if area.sum() < 25:
        return None
    scale = min(merged.shape)
    # Leave eyes, brows and their immediate border untouched regardless of
    # the proposal source. Avoid a global rule for unknown or other people.
    protect = (merged == 2) | (merged == 3) | (view["face"] == 2) | (view["face"] == 3)
    eye = cv.dilate(protect.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    allowed = area & ~eye
    answer = np.zeros_like(merged)
    count = max(8, round(scale**2 * 0.001))
    hand = (body == 13) & (bc >= 0.5) & belong
    arm = np.isin(gear, (14, 15)) & (gc > 0.60)
    coherent = components(hand, hand & (bc > 0.72), hand & ~area, count)
    trust = coherent & arm & (bc >= 0.68)
    if mode != "consensus":
        trust |= coherent & (bc >= 0.84)
    answer[allowed & trust] = REASONS["hand"]
    if mode in ("accessories", "contact", "corroborated"):
        # Only protect an already supported accessory where the independent
        # body class and the fused clothing class agree. Never infer an
        # object from a bright pixel, black line or skin colour alone.
        for raw, fused, name in (
            (11, 3, "glasses"),
            (9, 1, "headpiece"),
            (8, 16, "accessory"),
            (10, 17, "accessory"),
        ):
            agree = (body == raw) & (bc > 0.62) & (gear == fused) & (gc > 0.62) & belong
            inside = components(
                agree, agree & ((bc > 0.72) | (gc > 0.72)), agree & ~area, max(4, count // 4)
            )
            answer[allowed & inside & ((score < 0.86) | (merged == 1))] = REASONS[name]
    if mode in ("contact", "corroborated"):
        # A glove, tool, or finger can be included in a parsed forearm.
        # Admit its tip only with both labels and a connected anchor off-face.
        limb = np.isin(body, (12, 13)) & (bc > 0.48) & arm & belong
        strong = limb & (bc > 0.74) & (gc > 0.78)
        connected = components(limb, strong, limb & ~area, count)
        answer[(answer == 0) & allowed & connected & strong] = REASONS["arm"]
    if mode == "corroborated":
        if (
            not isinstance(fingers, np.ndarray)
            or fingers.shape != answer.shape
            or fingers.dtype != np.bool_
        ):
            return None
        # A hand keypoint hint can only reinforce semantically supported
        # contours; a projected fingertip alone never suppresses cheek tissue.
        weak = (hand | arm | ((body == 12) & (bc > 0.58))) & belong
        radius = max(1, round(scale * 0.015))
        dilated = cv.dilate(
            weak.astype(np.uint8), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        ).astype(bool)
        answer[(answer == 0) & allowed & fingers & dilated] = REASONS["fingers"]
    # A proposed change over a large fraction indicates a problematic
    # registration. Abstain entirely rather than removing a whole face.
    if np.count_nonzero(answer) > 0.22 * area.sum():
        return np.zeros_like(answer)
    return answer
