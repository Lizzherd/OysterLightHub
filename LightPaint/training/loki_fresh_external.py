"""Open real-room and isolated-object probes only after a train-only choice.

SyncLight supplies fewer than 20 physical emitters per view. Compare just two
single-frame statistics on different lights. Never fabricate extra directions.
"""

import argparse
import tarfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from loki import LABELS, MODELS, TREE, valid
from loki_fresh_data import (
    CAMERAS,
    OBJECTS,
    digest,
    image_path,
    object_list,
    packets,
    read,
    require,
    room_list,
    sha,
    write,
)
from loki_fresh_samples import LOCK, config, features, frame_terms, neighborhood, region
from loki_samples import cv, np, stats
from PIL import Image, ImageDraw

ROOM_SIZE = (400, 300)
RAW_SETTINGS = {
    "half_size": True,
    "use_camera_wb": True,
    "no_auto_bright": True,
    "bright": 2.0,
    "gamma": (2.222, 4.5),
    "output_bps": 8,
}


def images(base, item):
    import rawpy

    file = base / item["path"]
    require(digest(file) == item["sha256"], "Unverified room archive")
    views = defaultdict(list)
    with tarfile.open(file) as z:
        for member in z:
            if member.isfile() and member.name.lower().endswith((".cr2", ".dng")):
                fields = Path(member.name).stem.split("_")
                require(
                    item["scene"] == fields[0] and member.size < 100_000_000, "Unexpected room member"
                )
                views[int(fields[1])].append((int(fields[2]), member))
        require(sum(len(v) for v in views.values()) == item["n_raw"], "Incomplete room archive")
        selected = sorted(views[min(views)])
        require(
            len(selected) > 1 and len(selected) == len({v[0] for v in selected}),
            "Need distinct sources",
        )
        frames = []
        for light, member in selected:
            payload = z.extractfile(member).read()
            with rawpy.imread(BytesIO(payload)) as raw:
                rgb = raw.postprocess(**RAW_SETTINGS)
            frames.append((light, sha(payload), cv.resize(rgb, ROOM_SIZE, interpolation=cv.INTER_AREA)))
    return min(views), frames


def preview(base):
    # Annotation is independent of all predictions. Preview brightness is
    # scaled only in the contact sheet, never in the features or measurements.
    config(base)
    folder = base / "labels"
    folder.mkdir(exist_ok=True)
    samples = []
    for row in sorted(room_list(base), key=lambda t: int(t["scene"][5:])):
        if not (base / row["path"]).is_file():
            continue
        cam, frames = images(base, row)
        total = np.mean([x.astype(float) ** 2.2 for _, _, x in frames], axis=0) ** (1 / 2.2)
        factor = 230 / max(1, float(np.percentile(total, 98)))
        view = Image.fromarray(np.clip(total * factor, 0, 255).round().astype("uint8"))
        samples.append((row["scene"], cam, len(frames), view))
        if len(samples) % 5 == 0:
            print("Previewed", len(samples), flush=True)
    # Only local contact sheets are stored. Never copy these photographs to git.
    for start in range(0, len(samples), 9):
        grid = Image.new("RGB", (3 * 410, 3 * 330), (28, 28, 30))
        for i, (name, cam, n, pic) in enumerate(samples[start : start + 9]):
            draw = ImageDraw.Draw(pic, "RGBA")
            for x in range(0, 400, 50):
                draw.line((x, 0, x, 299), (255, 255, 255, 56))
                draw.text((x + 2, 1), str(x), fill="yellow", stroke_fill="black", stroke_width=1)
            for y in range(50, 300, 50):
                draw.line((0, y, 399, y), (255, 255, 255, 56))
                draw.text((2, y), str(y), fill="yellow", stroke_fill="black", stroke_width=1)
            x = (i % 3) * 410
            y = (i // 3) * 330
            grid.paste(pic, (x, y))
            ImageDraw.Draw(grid).text(
                (x + 3, y + 302), f"{name} camera {cam} / {n} measured lights", fill="white"
            )
        grid.save(folder / f"contact-{start // 9}.jpg", quality=93)


def eligible(base, kind):
    thresholds = config(base)["externalGates"]
    study = read(base / "selection.json")
    final = read(base / "final.json")
    artifact = read(base / "candidate.json")
    candidate = study.get("chosen")
    require(
        candidate
        and any(
            r["passed"] and r["version"] == candidate["version"] and r["blend"] == candidate["blend"]
            for r in study["results"]
        ),
        "No train-only selection",
    )
    require(study["protocol"] == final["protocol"] == artifact["lock"] == LOCK, "Invalid study lock")
    require(final["sizePassed"] and final["bytes"] <= thresholds["costLimitBytes"], "Candidate too large")
    require(
        final["selection"] == digest(base / "selection.json")
        and final["candidate"] == digest(base / "candidate.json"),
        "Changed choice or weights",
    )
    require(
        artifact["version"] == candidate["version"] and artifact["blend"] == candidate["blend"],
        "Choice mismatch",
    )
    require(
        artifact["baseline"] == study["baselineDigest"] == digest(MODELS / "loki.json"),
        "Changed baseline",
    )
    dest = base / (kind + "-report.json")
    require(not dest.exists(), "External scoring is sealed")
    manifest = read(base / (kind + "-manifest.json"))
    checksums = {r["path"]: r["sha256"] for r in manifest}
    require(len(checksums) == len(manifest) == (34 if kind == "rooms" else 1326), "Incomplete files")
    header = {
        "kind": kind,
        "protocol": LOCK,
        "candidate": candidate,
        "baseline": TREE,
        "weightSHA256": final["candidate"],
        "inputsSHA256": digest(base / (kind + "-manifest.json")),
        "files": len(checksums),
        "bytes": sum(r["bytes"] for r in manifest),
    }
    return thresholds, artifact, dest, checksums, header


def row_features(rgb, locations, key):
    terms = frame_terms(rgb)
    if not valid(terms):
        return None
    y = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).ravel()
    luma = np.percentile(y[locations], [10, 50, 90]).round(1).tolist()
    geo = region(locations, w=rgb.shape[1], h=rgb.shape[0])
    return features(terms, luma, key, geo, neighborhood(rgb, geo, luma, terms))


def estimate(rows, artifact):
    from loki import predict
    from loki_fresh_fit import replay, short
    from loki_hybrid import expected_bounds

    x = np.asarray(rows, dtype=float)
    ref = predict(
        {"x": short(x), "old": np.zeros((len(x), 5, 3)), "use": np.ones(len(x), bool)},
        read(MODELS / "loki.json"),
    )
    alt = ref + (replay(x, artifact) - ref) * artifact["blend"]
    require(expected_bounds(ref) and expected_bounds(alt), "External prediction not bounded")
    return ref, alt


def numbers(array):
    return np.round(np.asarray(array, dtype=float), 6).tolist()


def summarize(ref, alt, targets):
    from loki import TARGETS, gain, rnd

    old = np.mean(list(ref.values()), axis=0)
    new = np.mean(list(alt.values()), axis=0)
    delta = gain(new, old)
    groups = {k: rnd(gain(alt[k], v).mean()) for k, v in sorted(ref.items())}
    return {
        "targets": [TARGETS[i] for i in targets],
        "baselineMAE": numbers(old),
        "candidateMAE": numbers(new),
        "gainPct": numbers(delta),
        "meanGainPct": rnd(delta.mean()),
        "byGroupMeanGainPct": groups,
    }, delta


ROOM_LOCK = "e8e57c1c086cca812c80efa307b16309da250b40c782b041093dde810e87fd3a"


def annotations():
    dest = Path(__file__).with_name("loki-fresh-rooms.json")
    require(sha(dest.read_bytes().replace(b"\r\n", b"\n")) == ROOM_LOCK, "Room annotation changed")
    groups = read(dest)["boxes"]
    require(
        len(groups) == 34 and len({v[0] for v in groups.values()}) == 22, "Unexpected location groups"
    )
    w, h = ROOM_SIZE
    for group, *zones in groups.values():
        occupied = np.zeros((h, w), np.uint8)
        for material, subject, a, b, c, d in zones:
            require(material in LABELS and len(subject) > 0 and len(group) > 0, "Bad label")
            require(0 <= a < c <= w and 0 <= b < d <= h and (c - a) * (d - b) >= 120, "Bad zone")
            require(not occupied[b:d, a:c].any(), "Overlapping surfaces")
            occupied[b:d, a:c] = 1
    return groups


def pair_targets(gray, positions):
    idx = positions[np.linspace(0, len(positions) - 1, min(1024, len(positions)), dtype=int)]
    y = gray.ravel()[idx]
    return [np.percentile(y, 95) - np.median(y), np.median(y)]


def room_errors(pred, y, indices, ids):
    e = np.abs(pred[indices][:, [2, 4], 1] - y)
    scenes = defaultdict(list)
    for row, (group, name) in zip(e, ids, strict=True):
        scenes[group, name].append(row)
    grouped = defaultdict(list)
    for (group, _), v in scenes.items():
        grouped[group].append(np.mean(v, axis=0))
    return {k: np.mean(v, axis=0) for k, v in grouped.items()}


def rooms(base):
    cfg, artifact, dest, checksums, report = eligible(base, "rooms")
    annotations_map = annotations()
    seen = set()
    eligible_zones = set()
    materials = defaultdict(int)
    rows, truth, indices, ids = [], [], [], []
    captured = room_list(base)
    require(set(annotations_map) == {r["scene"] for r in captured}, "Different scene IDs")
    for i, row in enumerate(captured):
        require(checksums[row["path"]] == row["sha256"], "Unexpected room")
        name = row["scene"]
        group, *zones = annotations_map[name]
        _, frames = images(base, row)
        gray = {}
        for light, hashcode, rgb in frames:
            require(hashcode not in seen, "Duplicate room photo")
            seen.add(hashcode)
            gray[light] = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        for j, (key, subject, a, b, c, d) in enumerate(zones):
            pos = (np.arange(b, d)[:, None] * ROOM_SIZE[0] + np.arange(a, c)).ravel()
            targets = {k: pair_targets(g, pos) for k, g in gray.items()}
            for light, _, rgb in frames:
                vector = row_features(rgb, pos, key)
                if vector is None:
                    continue
                if (name, j) not in eligible_zones:
                    materials[key] += 1
                    eligible_zones.add((name, j))
                for other, values in targets.items():
                    if light != other:
                        indices.append(len(rows))
                        truth.append(values)
                        ids.append((group, name))
                rows.append(vector)
        if i % 5 == 4:
            print("Measured rooms", i + 1, flush=True)
    require(rows and len(set(indices)) == len(rows), "No cross-light room measurements")
    scores = [
        room_errors(pred, np.asarray(truth), np.asarray(indices), ids)
        for pred in estimate(rows, artifact)
    ]
    result, delta = summarize(*scores, [2, 4])
    n = len(scores[0])
    improved = sum(v > 0 for v in result["byGroupMeanGainPct"].values())
    checks = {
        "rooms": n >= cfg["minRoomGroups"],
        "zones": len(eligible_zones) >= cfg["minRoomZones"],
        "mean": bool(delta.mean() >= cfg["minRoomMeanGainPct"]),
        "worstTask": bool(delta.min() >= cfg["worstRoomTaskGainPct"]),
        "improvedFraction": improved / n >= cfg["minRoomImprovementShare"],
    }
    report.update(
        {
            "annotationSHA256": ROOM_LOCK,
            "processing": RAW_SETTINGS,
            "totalGroups": 22,
            "totalCaptures": 34,
            "totalZones": 69,
            "photos": len(seen),
            "roomGroups": n,
            "usableCaptures": len(set(ids)),
            "zones": len(eligible_zones),
            "materials": dict(sorted(materials.items())),
            "inputs": len(rows),
            "crossLightPairs": len(truth),
            "improvedGroups": improved,
            "diagnosticOnly": "Sparse 2-4 light observations. Compare single alternate frames only. No 20-light ground truth.",
            **result,
            "gates": checks,
            "passed": all(checks.values()),
        }
    )
    write(dest, report)
    print("Locked external rooms", report, flush=True)


def object_crop(mask):
    require(mask.shape == (4096, 3000) and mask.max() == 255, "Expected OLAT binary mask")
    small = cv.resize(mask, (750, 1024), interpolation=cv.INTER_NEAREST)
    a, b, w, h = cv.boundingRect(small)
    dx, dy = round(0.05 * w), round(0.05 * h)
    box = np.s_[
        max(0, b - dy) : min(small.shape[0], b + h + dy), max(0, a - dx) : min(small.shape[1], a + w + dx)
    ]
    positions = np.flatnonzero(
        cv.resize(small[box], (375, 250), interpolation=cv.INTER_NEAREST).ravel() >= 128
    )
    require(len(positions) >= 120, "Empty object")
    return box, positions


def observations(base, checksums, seen, item, cam):
    def verified(index, flag):
        path = image_path(item["data_name"], cam, index)
        data = (base / path).read_bytes()
        h = sha(data)
        require(h == checksums[path], "OLAT asset mismatch")
        require(h not in seen, "Duplicate OLAT photo")
        seen.add(h)
        image = cv.imdecode(np.frombuffer(data, np.uint8), flag)
        require(image is not None, "Bad OLAT asset")
        return image

    def crop(n):
        image = verified(n, cv.IMREAD_REDUCED_COLOR_4)
        require(image.shape[:2] == (1024, 750), "Frame and mask resolutions disagree")
        return cv.resize(image[box], (375, 250), interpolation=cv.INTER_AREA)

    key = OBJECTS[item["id"]]
    box, pos = object_crop(verified(None, cv.IMREAD_GRAYSCALE))
    for source, target in packets():
        values = stats([cv.cvtColor(crop(light), cv.COLOR_BGR2GRAY) for light in target], {key: pos})[key]
        for light in source:
            x = row_features(cv.cvtColor(crop(light), cv.COLOR_BGR2RGB), pos, key)
            if x is not None:
                yield x, values


def prepare_object(base, item, verified=None):
    """Cache measurements only. No model output is computed here."""
    from loki_fresh_data import complete

    indices = [None, *(n for s, t in packets() for n in s + t)]
    paths = [image_path(item["data_name"], c, n) for c in CAMERAS for n in indices]
    require(len(set(paths)) == 102, "Unexpected view or light count")
    if not all((base / f).is_file() and complete(base / f, f) for f in paths):
        require(verified is None, "Missing or damaged object input")
        return None
    checksums = {p: digest(base / p) for p in paths}
    if verified is not None:
        require(all(verified.get(p) == h for p, h in checksums.items()), "Changed measurement inputs")
    cache_path = base / "measurements"
    cache_path.mkdir(exist_ok=True)
    dest = cache_path / ("olat-" + str(item["id"]) + ".json")
    receipt = dest.with_suffix(".sha256")
    header = {
        "protocol": LOCK,
        "preprocessing": "Loki/OLAT/crop5/v1",
        "object": item["id"],
        "photosAndMasks": checksums,
    }
    if dest.is_file():
        require(receipt.is_file() and receipt.read_text("ascii") == digest(dest), "Changed measurements")
        entry = read(dest)
        require(entry["header"] == header, "Changed cache inputs")
        return entry
    seen = set()
    rows = [row for cam in CAMERAS for row in observations(base, checksums, seen, item, cam)]
    require(len(seen) == len(paths), "Missing or duplicated observation")
    entry = {"header": header, "rows": rows}
    write(dest, entry)
    receipt.write_text(digest(dest), encoding="ascii")
    return entry


def prepare(base):
    config(base)
    done = sum(prepare_object(base, item) is not None for item in object_list(base))
    print("Measurement packs built", done, "of", len(OBJECTS), "without model scoring", flush=True)


def objects(base):
    cfg, artifact, dest, checksums, report = eligible(base, "objects")
    from loki import gain, metrics, pin_delta, rnd

    counts = {}
    seen = set()
    rows, truth, ids = [], [], []
    for item in object_list(base):
        code = str(item["id"])
        pack = prepare_object(base, item, checksums)
        counts[code] = len(pack["rows"])
        seen.update(pack["header"]["photosAndMasks"].values())
        for x, values in pack["rows"]:
            rows.append(x)
            ids.append(code)
            truth.append(values)
        print("Measured OLAT object", code, flush=True)
    require(rows and len(seen) == len(checksums), "Missing OLAT photos")
    data = {"building": np.asarray(ids), "y": np.asarray(truth)}
    old, new = [metrics(data, pred) for pred in estimate(rows, artifact)]
    scores = [{key: v[0] for key, v in res["each"].items()} for res in [old, new]]
    result, delta = summarize(*scores, list(range(5)))
    pin = pin_delta(new, old)
    n = len(set(ids))
    checks = {
        "objects": n >= cfg["minUsableObjects"],
        "mean": bool(delta.mean() >= cfg["minObjectGainPct"]),
        "worstTask": bool(delta.min() >= cfg["worstObjectTaskPct"]),
        "pinball": bool(pin >= cfg["objectPinballGainMinPct"]),
    }
    report.update(
        {
            "diagnosticOnly": "Masked OLAT crops, using the known material and bypassing the room gate. Equal weight per physical object.",
            "preparedObjects": len(OBJECTS),
            "usableObjects": n,
            "cameras": list(CAMERAS),
            "inputDirections": 10,
            "targetDirections": 40,
            "masks": 26,
            "photos": 1300,
            "usableInputs": len(ids),
            "inputsByObject": counts,
            "excludedInputs": 260 - len(ids),
            "pinballMeanGainPct": rnd(pin),
            "pinballGainPct": numbers(gain(new["pinball"], old["pinball"])),
            "byObjectHighlightGainPct": {
                key: rnd(gain(v[0][2], old["each"][key][0][2])) for key, v in new["each"].items()
            },
            "baselineCoverage": numbers(old["coverage"]),
            "candidateCoverage": numbers(new["coverage"]),
            **result,
            "gates": checks,
            "passed": all(checks.values()),
        }
    )
    write(dest, report)
    print("Locked external objects", report, flush=True)


def action():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preview", "rooms", "objects", "prepare"))
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    if a.mode == "preview":
        preview(a.cache)
    elif a.mode == "rooms":
        rooms(a.cache)
    elif a.mode == "prepare":
        prepare(a.cache)
    else:
        objects(a.cache)


if __name__ == "__main__":
    action()
