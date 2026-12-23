"""Audit the Sif Node observer on private Pyrois splits, never fit to them.

The cache contains only offline Apollo proposals. Ground truth masks are read
independently from their original paired archives. Per-side sample indices and
colour values pass through memory and are never written to the final report.
"""

import argparse
import base64
import json
import subprocess
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import sif_observation_data as src
from sif_observation_data import HERE, LOCK, cv, data

DEV = ("dev", "renderdev")
TEST = ("hold", "rendertest")
CLIENT = HERE / "sif_observation_io.js"
SAMPLER = HERE.parent / "lib" / "sif-observations.js"
FILES = [CLIENT, SAMPLER, Path(__file__).resolve(), HERE / "sif_observation_data.py"]
SKIN_THRESHOLD, HAIR_THRESHOLD = 0.80, 0.70


def hashes():
    return {f.name: data.digest(f.read_bytes().replace(b"\r\n", b"\n")) for f in FILES}


@contextmanager
def observer():
    with subprocess.Popen(
        ["node", str(CLIENT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
    ) as pipe:

        def send(entry, rgb):
            rgba = cv.cvtColor(rgb, cv.COLOR_RGB2RGBA)
            raw = base64.b64encode(rgba.tobytes()).decode("ascii")
            request = {"face": entry["face"], "report": entry["report"], "rgba": raw}
            pipe.stdin.write(json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n")
            pipe.stdin.flush()
            message = pipe.stdout.readline()
            if not message:
                raise RuntimeError("Node sampler stopped")
            return json.loads(message)

        try:
            yield send
        finally:
            pipe.stdin.close()
            if pipe.wait(timeout=10):
                raise RuntimeError("Node sampler failed")


def cheek_truth(face, lbl, sign):
    # Construct the original disk independently from the corresponding eye.
    a, b, _, c, d = np.asarray(face["points"], float)
    gap = np.linalg.norm(b - a)
    right = (b - a) / gap
    down = np.array([-right[1], right[0]])
    shift = np.dot((c + d - a - b) * 0.5, down)
    cx, cy = (a if sign == -1 else b) - sign * 0.045 * gap * right + 0.52 * shift * down
    r = max(2, 0.135 * gap)
    yy, xx = np.ogrid[: lbl.shape[0], : lbl.shape[1]]
    region = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r
    take = region & (lbl != 255)
    return float(np.mean(lbl[take] == 1)) if take.any() else None


def quantile(arr, p):
    return int(np.sort(arr)[int((len(arr) - 1) * p)])


def reading(rgb, lbl, pixels, truth, expected):
    where = np.asarray(pixels, dtype=np.int64)
    if (
        not len(where)
        or len(np.unique(where)) != len(where)
        or where.min() < 0
        or where.max() >= lbl.size
    ):
        raise ValueError("Invalid support")
    colors = rgb.reshape(-1, 3)[where].astype(np.int64)
    vals = (colors @ [2126, 7152, 722] + 5000) // 10000
    if (quantile(vals, 0.5), quantile(vals, 0.9)) != (expected["p50"], expected["p90"]):
        raise ValueError("Node and Python luminance disagree")
    if "redMinusBlue" in expected and expected["redMinusBlue"] != quantile(
        colors[:, 0] - colors[:, 2], 0.5
    ):
        raise ValueError("Node and Python colour disagree")
    labels = lbl.ravel()[where]
    known = labels != 255
    if not known.any():
        raise ValueError("No labelled support")
    clean = vals[labels == truth]
    return {
        "pixels": len(where),
        "labelled": int(known.sum()),
        "true": len(clean),
        "purity": float(len(clean) / known.sum()),
        "drift": abs(quantile(clean, 0.5) - expected["p50"]) if len(clean) else None,
        "tailDrift": abs(quantile(clean, 0.9) - expected["p90"]) if len(clean) else None,
        "correctedMedian": quantile(clean, 0.5) if len(clean) else None,
    }


def side_records(entry, rgb, lbl, render, order, result):
    rows = []
    if result["state"] in ("noLocator", "noGeometry"):
        return rows
    measures = result.get("readings", {})
    traces = result.get("support", {})
    for name, sign in (("left", -1), ("right", 1)):
        support = traces.get(name, {})
        skin = measures.get("cheeks", {}).get(name)
        edge = measures.get("edges", {}).get(name)
        if (
            bool(skin) != ("skin" in support)
            or bool(edge) != ("hair" in support)
            or bool(edge) != ("background" in support)
        ):
            raise ValueError("Incorrect observation structure")
        row = {
            "frame": order,
            "skinSupport": cheek_truth(entry["face"], lbl, sign),
            "warning": name in measures.get("review", []),
        }
        if row["warning"] and (skin or row["skinSupport"] is None):
            raise ValueError("Inconsistent cheek abstention")
        if skin:
            row["skin"] = reading(rgb, lbl, support["skin"], 1, skin)
        if edge:
            if set(support["background"]) & set(support["hair"]):
                raise ValueError("Overlapping observations")
            row["hair"] = reading(rgb, lbl, support["hair"], 13 if render else 10, edge["hair"])
            if edge["hair"]["p50"] - edge["background"]["p50"] != edge["hairMinusBackground"]:
                raise ValueError("Signed separation mismatch")
            bg = reading(rgb, lbl, support["background"], 0, edge["background"])
            if render:
                row["background"] = bg
                h = row["hair"]["correctedMedian"]
                b = bg["correctedMedian"]
                if h is not None and b is not None:
                    row["pairDrift"] = abs(h - b - edge["hairMinusBackground"])
            else:
                # LaPa's class 0 also includes clothes. Never score it as depth.
                row["other"] = bg
        rows.append(row)
    return rows


def summary(items):
    arr = np.asarray([x for x in items if x is not None], float)
    if not len(arr):
        return {"count": 0}
    return {
        "count": len(arr),
        "mean": float(arr.mean()),
        **{
            k: float(np.quantile(arr, p))
            for k, p in (("p10", 0.10), ("median", 0.5), ("p90", 0.90))
        },
    }


def region(rows, key):
    bucket = [r[key] for r in rows if key in r]
    out = {"frames": len({r["frame"] for r in rows if key in r}), "sides": len(bucket)}
    if not bucket:
        return out
    threshold = SKIN_THRESHOLD if key == "skin" else HAIR_THRESHOLD
    total = sum(r["pixels"] for r in bucket)
    known = sum(r["labelled"] for r in bucket)
    ntrue = sum(r["true"] for r in bucket)
    return {
        **out,
        "total": total,
        "labelled": known,
        "true": ntrue,
        "pixelShare": ntrue / known,
        "sidePurity": summary(r["purity"] for r in bucket),
        "threshold": threshold,
        "sidePassShare": sum(r["purity"] >= threshold for r in bucket) / len(bucket),
        "sidesWithNoCorrectPixels": sum(not r["true"] for r in bucket),
        "absoluteMedianShift": summary(r["drift"] for r in bucket),
        "absoluteP90Shift": summary(r["tailDrift"] for r in bucket),
    }


def evaluate(root, part, send, partial=False):
    rendered = part.startswith("render")
    rows = []
    states = Counter()
    devices = {}
    for i, (name, rgb, lbl, key) in enumerate(src.views(root, part)):
        if partial and not name.exists():
            break
        entry = src.prepared(name, key)
        devices.update(entry["devices"])
        res = send(entry, rgb) if entry["face"] else {"state": "noLocator"}
        states[res["state"]] += 1
        rows.extend(side_records(entry, rgb, lbl, rendered, i, res))
    weak = [r for r in rows if r["skinSupport"] is not None and r["skinSupport"] < 0.80]
    warnings = [r for r in rows if r["warning"]]
    yes = sum(r["warning"] for r in weak)
    return {
        "frames": sum(states.values()),
        "states": dict(states),
        "eligibleSides": len(rows),
        "devices": devices,
        "skin": region(rows, "skin"),
        "hair": region(rows, "hair"),
        "background": region(rows, "background") if rendered else None,
        "otherOnly": region(rows, "other") if not rendered else None,
        "absolutePairShift": summary(r.get("pairDrift") for r in rows) if rendered else None,
        "warning": {
            "below80": len(weak),
            "marked": len(warnings),
            "confirmed": yes,
            "precision": yes / len(warnings) if warnings else None,
            "fractionOfWeakCovered": yes / len(weak) if weak else None,
            "measuredDespiteWeakLabel": sum("skin" in r for r in weak),
        },
    }


def gates(results):
    face = all(
        x["skin"]["sides"] >= 30
        and x["skin"]["sidePurity"]["median"] >= 0.90
        and x["skin"]["sidePassShare"] >= 0.80
        for x in results
    )
    edge = all(
        a["sides"] >= 12
        and a["sidePurity"]["median"] >= 0.85
        and a["sidePassShare"] >= 0.75
        and a["absoluteMedianShift"]["median"] <= 5
        for x in results
        for a in (x["hair"], x["background"])
        if a is not None
    )
    warning = all(x["warning"]["marked"] >= 5 and x["warning"]["precision"] >= 0.6 for x in results)
    return {"cheek": face, "edge": edge, "warning": warning}


def main(root, stage):
    src.check()
    directory = root / "sif-obs-1"
    freeze = directory / "freeze.json"
    signature = {"protocol": LOCK, "sourceSha256": hashes()}
    if stage == "confirm" and (not freeze.is_file() or data.read(freeze) != signature):
        raise ValueError("Freeze the observation implementation before confirming")
    groups = TEST if stage == "confirm" else DEV
    with observer() as send:
        results = {k: evaluate(root, k, send, stage == "partial") for k in groups}
    report = {
        **signature,
        "version": "1.0.0",
        "status": stage,
        "note": "Per-side checks of actual sample positions against independent semantic labels. No fit, no exposure or aesthetic score. LaPa 0 does not imply background. Median shifts exclude sides without any correctly labelled pixel.",
        "groups": results,
        "checks": gates(list(results.values())),
    }
    if stage != "partial":
        if any(x["frames"] != src.CFG["parts"][k] for k, x in results.items()):
            raise ValueError("Incomplete evaluation")
        if stage == "freeze":
            if freeze.exists() and data.read(freeze) != signature:
                raise ValueError("Already frozen")
            data.write(freeze, signature)
        dest = directory / ("confirmation.json" if stage == "confirm" else "development.json")
        data.write(dest, report)
    for name, result in results.items():
        print(name, result["states"], result["warning"], flush=True)
        for key in ("skin", "hair", "background"):
            group = result[key]
            if group and group["sides"]:
                print(
                    key,
                    group["sides"],
                    group["sidePurity"]["median"],
                    group["sidePassShare"],
                    group["absoluteMedianShift"].get("median"),
                )
    print(report["checks"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("stage", choices=["partial", "dev", "freeze", "confirm"])
    args = p.parse_args()
    main(args.private, args.stage)
