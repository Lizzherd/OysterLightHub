"""Supplementary check of Sif's observed skin colour and high-light readings.

Compare a reported measurement with independent skin labels over the *whole*
original cheek disk. This descriptive diagnostic cannot change release gates.
"""

import argparse
from pathlib import Path

import numpy as np
import sif_observation_audit as audit
from sif_observation_data import LOCK, data, prepared, views

P90_CAUTION = 240
MINIMUM = 9


def cheek(face, labels, sign):
    left, right, _, a, b = np.asarray(face["points"], float)
    centre = (left + right) * 0.5
    x = right - left
    gap = np.linalg.norm(x)
    y = np.array([-x[1], x[0]]) / gap
    position = centre + sign * 0.455 * x + 0.52 * np.dot((a + b) * 0.5 - centre, y) * y
    radius = max(2.0, gap * 0.135)
    v, u = np.ogrid[: labels.shape[0], : labels.shape[1]]
    disk = (u + 0.5 - position[0]) ** 2 + (v + 0.5 - position[1]) ** 2 <= radius**2
    support = audit.cheek_truth(face, labels, sign)
    known = disk & (labels != 255)
    if support is None or not known.any() or np.mean(labels[known] == 1) != support:
        raise ValueError("Mismatch between independent cheek regions")
    return disk & (labels == 1)


def measure(pixels):
    c = pixels.astype(np.int64)
    l = (c @ [2126, 7152, 722] + 5000) // 10000
    return {
        "p50": audit.quantile(l, 0.5),
        "p90": audit.quantile(l, 0.9),
        "redMinusBlue": audit.quantile(c[:, 0] - c[:, 2], 0.5),
    }


def compare(root, part, send):
    results = []
    skipped = 0
    for name, rgb, labels, digest in views(root, part):
        entry = prepared(name, digest)
        if not entry["face"]:
            continue
        res = send(entry, rgb)
        sides = res.get("readings", {}).get("cheeks", {})
        for key, value in sides.items():
            disk = cheek(entry["face"], labels, -1 if key == "left" else 1)
            if disk.sum() < MINIMUM:
                skipped += 1
                continue
            truth = measure(rgb[disk])
            results.append((value, truth))
    return {
        "pairedSides": len(results),
        "notEnoughLabelledSkin": skipped,
        "absoluteError": {
            k: audit.summary(abs(a[k] - b[k]) for a, b in results)
            for k in ("p50", "p90", "redMinusBlue")
        },
        "nearWhite": {
            "both": sum(a["p90"] >= P90_CAUTION and b["p90"] >= P90_CAUTION for a, b in results),
            "observationOnly": sum(a["p90"] >= P90_CAUTION > b["p90"] for a, b in results),
            "referenceOnly": sum(a["p90"] < P90_CAUTION <= b["p90"] for a, b in results),
            "neither": sum(max(a["p90"], b["p90"]) < P90_CAUTION for a, b in results),
        },
    }


def run(root, stage):
    audit.src.check()
    dest = root / "sif-obs-1"
    lock = dest / "color-freeze.json"
    main = {"protocol": LOCK, "sourceSha256": audit.hashes()}
    if main != data.read(dest / "freeze.json"):
        raise ValueError("The initial observation audit must be frozen")
    signature = {
        **main,
        "colorSha256": data.digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        "supplement": "1.0.0",
        "threshold": P90_CAUTION,
        "minimumSkinPixels": MINIMUM,
    }
    if stage == "freeze":
        if (dest / "confirmation.json").exists():
            raise ValueError("Cannot freeze after opening confirmation")
        if lock.exists() and data.read(lock) != signature:
            raise ValueError("Already frozen")
        data.write(lock, signature)
        return
    confirmation = data.read(dest / "confirmation.json")
    if signature != data.read(lock) or any(confirmation[k] != v for k, v in main.items()):
        raise ValueError("Unmatched audit")
    with audit.observer() as send:
        groups = {part: compare(root, part, send) for part in audit.TEST}
    for part, r in groups.items():
        total = confirmation["groups"][part]["skin"]["sides"]
        if r["pairedSides"] + r["notEnoughLabelledSkin"] != total:
            raise ValueError("Inconsistent side count")
    data.write(
        dest / "color-confirmation.json",
        {
            **signature,
            "note": "Only cheeks returned by the original observer. Whole-disk human or rendered skin labels, minimum 9 pixels. A high display P90 is a cue for inspection, never a clipping classification. No fit or release gate.",
            "groups": groups,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("stage", choices=["freeze", "confirm"])
    args = parser.parse_args()
    run(args.private, args.stage)
