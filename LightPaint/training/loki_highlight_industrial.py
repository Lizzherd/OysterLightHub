"""Controlled-light material stress measurement on the official DiLiGenT10² release.

Only the BALL group can be inspected for preparation. No mood, artistic,
person or room judgement is inferred from these small machined specimens.
Do not publish source frames, masks, camera files, or model parameters.
"""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from loki import HERE, MODELS, Q, gain
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_external import estimate, row_features
from loki_highlight import highlight_only
from loki_highlight_support import adjust, check_source, trust
from loki_samples import cv, np, stats

LOCK = "b547ecbbd03a0c61de8221be69f848e84e7d3150ab917005dec93ef40c8a0f93"
RELEASE = "cd387b09b2156e8a916eb560a569f76ee3c34d3c5d45ba48ed18696188c8eb58"
PLAN = HERE / "loki-industrial-plan.json"
SIDE = 320


def config(base):
    data = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(data) == LOCK, "Changed industrial protocol")
    log = base / PLAN.name
    if not log.exists():
        log.write_bytes(data)
    require(sha(log.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Local protocol mismatch")
    return read(log)


def lighting(plan):
    p = plan["lights"]
    order = sorted(range(1, p["count"] + 1), key=lambda n: sha((p["prefix"] + str(n)).encode("ascii")))
    blocks = [
        (order[j : j + p["inputs"]], order[j + p["inputs"] : j + p["block"]])
        for j in range(0, p["count"], p["block"])
    ]
    require(
        len(blocks) == 4 and all(len(x) == 5 and len(y) == 20 for x, y in blocks),
        "Changed direction count",
    )
    return blocks


def index(archive, plan):
    """Only read known members in place. Never unpack arbitrary archive paths."""
    images = {}
    extras = []
    root = plan["memberRoot"]
    shape_names = {plan["pilot"], *plan["expectedShapes"]}
    expected = {
        "filenames.txt",
        "light_directions.txt",
        "light_intensities.txt",
        "mask.png",
        *(str(i) + ".png" for i in range(1, 101)),
    }
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        path = entry.filename.split("/")
        if len(path) != 3 or path[0] != root or path[-1] not in expected:
            extras.append(entry.filename)
            continue
        code = path[1].upper().rsplit("_", 1)
        if len(code) != 2 or code[0] not in shape_names or code[1] not in plan["materials"]:
            extras.append(entry.filename)
            continue
        key = tuple(code)
        current = images.setdefault(key, {})
        require(
            path[-1] not in current and 0 < entry.file_size < 5_000_000, "Invalid or duplicate member"
        )
        current[path[-1]] = entry.filename
    missing = {}
    for shape in sorted(shape_names):
        for material in sorted(plan["materials"]):
            key = shape, material
            absent = expected - set(images.get(key, {}))
            if absent:
                missing["_".join(key)] = len(absent)
    return images, missing, extras


def srgb_lut():
    v = np.arange(256, dtype=float) / 255
    return (
        np.rint(255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055))
        .clip(0, 255)
        .astype(np.uint8)
    )


def surface(mask):
    require(
        mask.shape == (1001, 1001) and np.all((mask == 0) | (mask == 255)), "Expected binary native mask"
    )
    a, b, w, h = cv.boundingRect(mask)
    require(w > 0 and h > 0, "Mask has no foreground")
    dx, dy = round(0.05 * w), round(0.05 * h)
    box = np.s_[max(0, b - dy) : min(1001, b + h + dy), max(0, a - dx) : min(1001, a + w + dx)]
    crop = cv.resize(mask[box], (SIDE, SIDE), interpolation=cv.INTER_NEAREST)
    inner = cv.erode(crop, np.ones((3, 3), np.uint8))
    return box, np.flatnonzero(inner.ravel() >= 128)


def array(data):
    return np.loadtxt(BytesIO(data), dtype=np.float64)


def measure(archive, files, material, plan):
    def member(name):
        return archive.read(files[name])

    names = member("filenames.txt").decode("ascii").splitlines()
    require(
        len(set(names)) == 100 and set(names) == {str(j) + ".png" for j in range(1, 101)},
        "Frame ordering mismatch",
    )
    directions = array(member("light_directions.txt"))
    intensity = array(member("light_intensities.txt"))
    require(directions.shape == intensity.shape == (100, 3), "Malformed lighting metadata")
    require(
        np.allclose(intensity, 1.0)
        and np.isfinite(directions).all()
        and np.max(np.abs(np.linalg.norm(directions, axis=1) - 1)) < 0.03,
        "Unexpected capture",
    )
    lookup = {int(n[:-4]): d for n, d in zip(names, directions, strict=True)}
    mask = cv.imdecode(np.frombuffer(member("mask.png"), np.uint8), cv.IMREAD_GRAYSCALE)
    require(mask is not None, "Missing specimen mask")
    crop, positions = surface(mask)
    lut = srgb_lut()
    hashes = []
    small = len(positions) < 120

    def frame(light):
        blob = member(str(light) + ".png")
        hashes.append(sha(blob))
        full = cv.imdecode(np.frombuffer(blob, np.uint8), cv.IMREAD_UNCHANGED)
        require(
            full is not None and full.shape == (1001, 1001, 3) and full.dtype == np.uint8,
            "Wrong photo format",
        )
        bgr = cv.LUT(full[crop], lut)
        return cv.resize(bgr, (SIDE, SIDE), interpolation=cv.INTER_AREA)

    key = plan["materials"][material]
    rows = []
    for src, targets in lighting(plan):
        frames = [cv.cvtColor(frame(n), cv.COLOR_BGR2GRAY) for n in targets]
        y = None if small else stats(frames, {key: positions})[key]
        for n in src:
            rgb = cv.cvtColor(frame(n), cv.COLOR_BGR2RGB)
            if small:
                continue
            x = row_features(rgb, positions, key)
            if x is None:
                continue
            z = lookup[n][2]
            zone = "front" if z >= 2 / 3 else "mid" if z >= 1 / 3 else "grazing"
            rows.append({"x": x, "y": y, "direction": zone})
    require(len(set(hashes)) == len(hashes) == 100, "Missing or repeated specimen photograph")
    return {"pixels": len(positions), "rows": rows, "photos": hashes, "maskSkipped": small}


def check_archive(path, plan):
    require(path.is_file() and path.stat().st_size > 0, "Provide the official release ZIP")
    with ZipFile(path) as archive:
        images, missing, extras = index(archive, plan)
    print("Specimens", len(images), "Missing", missing, "Additional entries", extras[:10], flush=True)
    return images, missing


def prepare(base, path):
    plan = config(base)
    images, missing = check_archive(path, plan)
    require(not missing, "Incomplete release. Do not score.")
    token = digest(path)
    require(token == RELEASE, "Changed archive. Use the official 2024-03-08 benchmark.")
    folder = base / "industrial-samples"
    folder.mkdir(exist_ok=True)
    manifest = {}
    seen = set()
    with ZipFile(path) as archive:
        for (shape, material), files in sorted(images.items()):
            if shape == plan["pilot"]:
                continue
            key = f"{shape}_{material}"
            out = folder / (key + ".json")
            header = {"protocol": LOCK, "name": key, "source": token}
            receipt = out.with_suffix(".sha256")
            if not out.exists():
                temp = measure(archive, files, material, plan)
                write(out, {**header, **temp})
                receipt.write_text(digest(out), encoding="ascii")
            require(
                receipt.is_file() and receipt.read_text("ascii") == digest(out), "Changed measurement"
            )
            data = read(out)
            require(all(data[k] == v for k, v in header.items()), "Changed measurement source")
            require(
                len(set(data["photos"])) == 100 and not seen.intersection(data["photos"]),
                "Repeated lighting photo",
            )
            seen.update(data["photos"])
            manifest[key] = digest(out)
            if len(manifest) % 10 == 0:
                print("Prepared", len(manifest), "of 90 specimens", flush=True)
    require(len(manifest) == 90 and len(seen) == 9000, "Incomplete measurement")
    evidence = {
        "protocol": LOCK,
        "source": token,
        "sourceBytes": path.stat().st_size,
        "observations": manifest,
    }
    dest = base / "industrial-manifest.json"
    if not dest.exists():
        write(dest, evidence)
    require(evidence == read(dest), "Unexpected source change")


def records(base, plan):
    file = base / "industrial-manifest.json"
    meta = read(file)
    require(meta["source"] == RELEASE, "Wrong archive recorded")
    expected = {f"{shape}_{m}" for shape in plan["expectedShapes"] for m in plan["materials"]}
    require(
        set(meta["observations"]) == expected and meta["protocol"] == LOCK, "Industrial subset changed"
    )
    x = []
    y = []
    specimens = []
    materials = []
    shapes = []
    directions = []
    counts = {}
    small = []
    for name, checksum in meta["observations"].items():
        path = base / "industrial-samples" / (name + ".json")
        require(digest(path) == checksum, "Changed measured records")
        data = read(path)
        require(
            data["name"] == name and data["protocol"] == LOCK and data["source"] == meta["source"],
            "Mismatched record",
        )
        rows = data["rows"]
        counts[name] = len(rows)
        require(len(rows) <= 20, "Too many test lights")
        if data["maskSkipped"]:
            small.append(name)
        for row in rows:
            key, mat = name.rsplit("_", 1)
            shapes.append(key)
            materials.append(mat)
            specimens.append(name)
            directions.append(row["direction"])
            x.append(row["x"])
            y.append(row["y"][2])
    header = {
        "protocol": LOCK,
        "archiveSHA256": meta["source"],
        "manifestSHA256": digest(file),
        "bytes": meta["sourceBytes"],
        "excludedPilotSpecimens": 10,
        "measuredSpecimens": len(counts),
        "measuredPhotos": len(counts) * 100,
        "measuredMasks": len(counts),
        "targetPhotos": len(counts) * 80,
        "inputPhotos": len(counts) * 20,
        "validInputs": len(x),
        "invalidInputs": len(counts) * 20 - len(x),
        "noValidSource": [k for k, v in counts.items() if v == 0],
        "validInputsBySpecimen": counts,
        "tooSmallMasks": small,
    }
    return header, {
        "x": np.asarray(x, dtype=float),
        "response": np.asarray(y, dtype=float),
        "specimen": np.asarray(specimens),
        "material": np.asarray(materials),
        "shape": np.asarray(shapes),
        "class": np.asarray([plan["materials"][m] for m in materials]),
        "source": np.asarray(directions),
    }


def registered_versions(base):
    from loki_highlight_calibration import config as calibration_config

    plan = config(base)
    addendum = calibration_config(base)["industrialAddendum"]
    variants = plan["variants"] + [addendum["appendVersion"]]
    require(
        addendum["extends"] == LOCK and variants == addendum["requireAllVersions"],
        "Industrial addendum and original study disagree",
    )
    return {**plan, "variants": variants}


def locked_profiles(base):
    from loki_highlight_calibration import LOCK as calibration_lock
    from loki_highlight_pairs import LOCK as mixer_lock
    from loki_highlight_support import LOCK as support_lock

    token = check_source(base)
    profiles = {}
    evidence = {}
    for name, lock in (("support", support_lock), ("mix", mixer_lock), ("calibration", calibration_lock)):
        r = base / (name + "-report.json")
        p = base / (name + ".json")
        receipt = read(r)
        require(
            receipt["protocol"] == lock
            and receipt["network"] == token
            and receipt["profile"] == digest(p)
            and receipt["passed"] == all(receipt["gates"].values()),
            "Changed model during stress audit",
        )
        model = read(p)
        require(
            model["protocol"] == lock and model["version"] == receipt["version"], "Wrong support variant"
        )
        profiles[name] = model
        evidence[receipt["version"]] = {
            "trainingPassed": receipt["passed"],
            "reportSHA256": digest(r),
            "profileSHA256": digest(p),
        }
    require(
        profiles["calibration"]["mixer"] == digest(base / "mix.json")
        and profiles["calibration"]["network"] == token
        and list(evidence) == registered_versions(base)["variants"][2:],
        "Invalid industrial study order or correction source",
    )
    return profiles, evidence


def outputs(base, x, profiles):
    from loki_fresh_fit import replay
    from loki_highlight_calibration import profile_weight
    from loki_highlight_mix import mix_weight
    from loki_highlight_pairs import config as mix_config

    artifact = read(base / "candidate.json")
    old, blend = estimate(x, artifact)
    candidate = highlight_only(old, blend)
    support = trust(x, profiles["support"])
    variants = [old, candidate, adjust(old, candidate, support)]
    coefficient = [np.zeros(len(old)), np.full(len(old), 0.65), 0.65 * support]
    network = replay(x, artifact)
    weight = mix_weight(x, old, network, profiles["mix"], mix_config(base))
    calibrated = profile_weight(weight, x, profiles["calibration"])
    for ratio in (weight, calibrated):
        variants.append(adjust(old, network, ratio))
        coefficient.append(ratio)
    require(
        all(np.array_equal(old[:, [0, 1, 3, 4]], v[:, [0, 1, 3, 4]]) for v in variants),
        "Other outputs changed",
    )
    return np.stack([v[:, 2] for v in variants], axis=1), np.stack(coefficient, axis=1)


def evaluate(rows, bands, weight, plan):
    require(
        bands.shape[:2] == weight.shape
        and len(bands) == len(rows["response"])
        and np.isfinite(bands).all()
        and (np.diff(bands, axis=2) >= 0).all(),
        "Invalid diagnostic intervals",
    )
    err = rows["response"][:, None, None] - bands
    quantiles = np.asarray(Q)
    loss = np.stack(
        [
            np.abs(err[:, :, 1]),
            np.maximum(err * quantiles, err * (quantiles - 1)).mean(axis=2),
            (err[:, :, 0] >= 0) & (err[:, :, 2] <= 0),
            weight,
            weight > 0,
        ],
        axis=2,
    )

    def subset(use, bootstrap=False):
        if not use.any():
            return {"inputs": 0, "specimens": 0, "shapes": 0}
        groups = rows["shape"][use]
        subjects = rows["specimen"][use]
        values = loss[use]
        by_shape = []
        for k in sorted(set(groups)):
            pack = [values[subjects == s].mean(axis=0) for s in sorted(set(subjects[groups == k]))]
            by_shape.append(np.mean(pack, axis=0))
        by_shape = np.stack(by_shape)
        total = by_shape.mean(axis=0)
        summary = {
            "inputs": int(use.sum()),
            "specimens": len(set(subjects)),
            "shapes": len(by_shape),
            "mae": total[:, 0].round(6).tolist(),
            "pinball": total[:, 1].round(6).tolist(),
            "maeGainPct": gain(total[:, 0], total[0, 0]).round(6).tolist(),
            "pinballGainPct": gain(total[:, 1], total[0, 1]).round(6).tolist(),
            "coverage": total[:, 2].round(6).tolist(),
            "meanNetworkWeight": total[:, 3].round(6).tolist(),
            "correctedShare": total[:, 4].round(6).tolist(),
            "shapesImproved": (by_shape[:, :, 0] < by_shape[:, 0:1, 0]).sum(axis=0).tolist(),
        }
        if bootstrap:
            picks = np.random.default_rng(743).integers(0, len(by_shape), size=(4000, len(by_shape)))
            draws = by_shape[picks, :, 0].mean(axis=1)
            ratio = gain(draws, draws[:, 0:1])
            summary["interval95Pct"] = np.percentile(ratio, [2.5, 97.5], axis=0).T.round(6).tolist()
        return summary

    groups = {g: subset(rows["class"] == g, True) for g in sorted(set(plan["materials"].values()))}
    metals = {k: subset(rows["material"] == k) for k in sorted(plan["materials"])}
    axes = {k: subset(rows["shape"] == k) for k in plan["expectedShapes"]}
    how = {k: subset(rows["source"] == k) for k in ["grazing", "mid", "front"]}
    cfg = plan["gates"]
    required = [groups[g] for g in cfg["primaryGroups"]]
    types = [metals[k] for k, v in plan["materials"].items() if v == "metal"]
    decisions = {}
    for j in range(1, bands.shape[1]):
        checks = {
            "groups": all(v["shapes"] >= cfg["minShapesPerGroup"] for v in required),
            "metal": all(v["shapes"] >= cfg["minShapesPerMetal"] for v in types),
            "mae": all(v["inputs"] > 0 and v["maeGainPct"][j] >= cfg["minGainPct"] for v in required),
            "pinball": all(
                v["inputs"] > 0 and v["pinballGainPct"][j] >= cfg["minPinballGainPct"] for v in required
            ),
            "metalFloor": all(
                v["inputs"] > 0 and v["maeGainPct"][j] >= cfg["minMetalGainPct"] for v in types
            ),
            "corrected": all(
                v["inputs"] > 0 and v["correctedShare"][j] >= cfg["minCorrectionShare"] for v in required
            ),
        }
        decisions[plan["variants"][j]] = {"gates": checks, "diagnosticPassed": all(checks.values())}
    return {
        "all": subset(np.ones(len(bands), dtype=bool), True),
        "byClass": groups,
        "byMaterial": metals,
        "byShape": axes,
        "bySourceAngle": how,
        "decisions": decisions,
    }


def score(base):
    from loki_highlight_calibration import LOCK as calibration_lock

    target = base / "industrial-report.json"
    require(not target.exists(), "Already evaluated")
    plan = registered_versions(base)
    models, evidence = locked_profiles(base)
    report, d = records(base, plan)
    versions = plan["variants"][: len(models) + 2]
    report.update(
        {
            "versions": versions,
            "addendum": calibration_lock,
            "primary": "1.8.0",
            "unchangedOutputs": [0, 1, 3, 4],
            "scope": "Separate diagnostic using isolated machined objects and known masks. Not an indoor scene result or an independent endorsement of glass behavior.",
            "deployment": False,
            "baselineSHA256": digest(MODELS / "loki.json"),
            "networkSHA256": check_source(base),
            "training": evidence,
        }
    )
    if len(d["x"]):
        predictions, fractions = outputs(base, d["x"], models)
        require(predictions.shape[1] == len(versions), "Incomplete stress comparison")
        report["identicalMixAndCalibration"] = bool(
            np.array_equal(predictions[:, -2], predictions[:, -1])
        )
        report.update(evaluate(d, predictions, fractions, plan))
    else:
        report.update(
            {
                "reason": "No source met the existing exposure requirements",
                "decisions": {
                    v: {"gates": {"support": False}, "diagnosticPassed": False} for v in versions[1:]
                },
            }
        )
    write(target, report)
    print(
        "Specimens eligible",
        report["measuredSpecimens"] - len(report["noValidSource"]),
        "inputs",
        report["validInputs"],
    )
    print(report.get("byClass", {}), report["decisions"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["index", "prepare", "score"])
    p.add_argument("base", type=Path)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    root = a.base
    archive_path = a.archive or root / "industrial" / "DiLiGenT102.zip"
    if a.command == "score":
        score(root)
    elif a.command == "prepare":
        prepare(root, archive_path)
    else:
        check_archive(archive_path, config(root))
