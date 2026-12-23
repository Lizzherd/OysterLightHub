"""COCO panoptic targets. Load only the selected building hypothesis after locking it."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
from thor17_data import PUBLIC, cv, office, pixels, require
from thor17_source import CFG, get_masks, metadata


def label_masks(bgr, segments):
    require(bgr.ndim == 3 and bgr.shape[2] == 3 and bgr.dtype == np.uint8, "Bad panoptic map")
    blue, green, red = (bgr[:, :, i].astype(np.uint32) for i in range(3))
    ids = red + 256 * green + 65536 * blue
    labels = {seg["id"]: seg for seg in segments}
    require(len(labels) == len(segments) and 0 not in labels, "Bad annotation IDs")
    uniq, counts = np.unique(ids, return_counts=True)
    observed = {int(k): int(n) for k, n in zip(uniq, counts, strict=True) if k}
    require(observed == {k: v["area"] for k, v in labels.items()}, "Panoptic label support changed")
    building = np.zeros_like(ids, dtype=np.uint8)
    person = np.zeros_like(ids, dtype=np.uint8)
    allpeople = np.zeros_like(ids, dtype=np.uint8)
    for k, item in labels.items():
        if item["category_id"] == CFG["person"]:
            mask = ids == k
            allpeople[mask] = 1
            if not item["iscrowd"]:
                person[mask] = 1
        if not item["iscrowd"] and item["category_id"] in CFG["building"]:
            building[ids == k] = 1
    kernel = np.ones((3, 3), np.uint8)
    radius = max(1, int(min(ids.shape) / 64 + 0.5))
    edge = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    guard = cv.dilate(allpeople, edge).astype(bool)
    return (cv.erode(building, kernel) > 0) & ~guard, cv.erode(person, kernel) > 0


def target(rgb, building, person):
    require(
        rgb.dtype == np.uint8 and rgb.shape[:2] == building.shape == person.shape and rgb.shape[2] == 3,
        "Different target geometry",
    )
    require(
        building.dtype == person.dtype == np.bool_ and not np.any(person & building), "Overlapping masks"
    )
    if (
        int(building.sum()) < 128
        or building.mean() < 0.005
        or int(person.sum()) < 128
        or person.mean() < 0.01
    ):
        return None
    values = rgb.astype(float)
    luma = values @ [0.2126, 0.7152, 0.0722]
    rb = values[:, :, 0] - values[:, :, 2]
    low, mid, high = np.percentile(luma[building], [5, 50, 95])
    return np.round(
        [
            mid - np.median(luma),
            high - mid,
            mid - low,
            np.median(rb[building]) - np.median(rb),
            mid - np.median(luma[person]),
        ],
        2,
    ).tolist()


def references(root, items):
    folder = office(root)
    source = get_masks(root)
    labels = {r["image_id"]: r for r in metadata(folder)["annotations"]}
    y = []
    cv.setNumThreads(1)
    with ZipFile(BytesIO(source)) as masks:
        for row in items:
            ref = labels[row["id"]]
            require(ref["file_name"] == f"{row['id']:012d}.png", "Wrong reference filename")
            raw = masks.read("panoptic_val2017/" + ref["file_name"])
            mask = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
            require(mask is not None, "Missing manual label")
            building, person = label_masks(mask, ref["segments_info"])
            y.append(target(pixels(root, row, PUBLIC), building, person))
    return y
