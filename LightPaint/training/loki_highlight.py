"""Measure a frozen one-target revision on public, same-camera light changes."""

import argparse
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from loki import LABELS, MODELS, TREE, Q, gain, metrics, rnd
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_external import estimate, pair_targets, row_features
from loki_fresh_fit import predictions
from loki_fresh_samples import cv, dataset, np
from loki_highlight_data import LOCK, config, jobs, manifest
from loki_hybrid import expected_bounds
from PIL import Image, ImageDraw

W, H = 400, 300
PROGRAM = "1.8.0"


def mobile_names(names, scene):
    # One physical capture; adjacent viewpoints must not inflate the sample.
    catalog = defaultdict(dict)
    for path in names:
        parts = path.split("/")
        if len(parts) < 3 or not any(p.lower() == scene + "1" for p in parts[:-2]):
            continue
        match = re.fullmatch(r"im0e([0-9]+)\.png", parts[-1])
        if match and re.fullmatch("[FLT][0-9]+", parts[-2]):
            catalog[parts[-2]][int(match[1])] = path
    require(len(catalog) >= 2, "No paired mobile shots")
    common = set.intersection(*(set(v) for v in catalog.values()))
    require(common, "No common exposure index")
    e = min(common, key=lambda k: (abs(k - 2), k))
    return {light: items[e] for light, items in sorted(catalog.items())}


def decode(raw):
    require(len(raw) <= 28_000_000 and raw.startswith(b"\x89PNG"), "Expected stereo PNG")
    picture = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    require(picture is not None and min(picture.shape[:2]) >= 250, "Invalid photograph")
    rgb = cv.cvtColor(cv.resize(picture, (W, H), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB)
    return sha(raw), rgb


def frames(year, scene, files):
    if year == 2014:
        result = {p.stem: decode(p.read_bytes()) for p in files}
        require(set(result) == {"im1", "im1L"}, "Not the published right-camera pair")
    else:
        require(len(files) == 1, "One archive per scene")
        with ZipFile(files[0]) as archive:
            if year == 2021:
                shots = mobile_names(archive.namelist(), scene)
            else:
                exposure = 1 if year == 2005 else 2
                shots = {str(i): f"{scene}/Illum{i}/Exp{exposure}/view1.png" for i in [1, 2, 3]}
            result = {}
            for light, name in shots.items():
                member = archive.getinfo(name)
                require(member.file_size <= 28_000_000, "Unusual size")
                result[light] = decode(archive.read(member))
    return result


def captures(base, plan, year=None):
    table = defaultdict(list)
    for y, name, job in jobs(plan):
        if year is None or y == year:
            table[y, name].append(base / job[0])
    for (y, name), paths in table.items():
        yield y, name, paths


def preview(base, year=None):
    # These private previews are only for choosing and checking region outlines.
    plan = config(base)
    folder = base / "labels"
    folder.mkdir(exist_ok=True)
    samples = []
    if year is None:
        for y in plan["collections"]:
            preview(base, int(y))
        return
    for y, name, paths in captures(base, plan, year):
        current = frames(y, name, paths)
        # Bright mobile flashes can obscure the background of a mean preview.
        # Use L0 only for mobile annotation, retaining all conditions for scoring.
        rgb = (
            current["L0"][1].astype(float)
            if y == 2021
            else np.mean([v[1].astype(float) ** 2.2 for v in current.values()], axis=0) ** (1 / 2.2)
        )
        factor = 222 / max(1, float(np.percentile(rgb, 98)))
        view = Image.fromarray(np.clip(rgb * factor, 0, 255).round().astype("uint8"))
        samples.append((name, len(current), view))
    for start in range(0, len(samples), 9):
        grid = Image.new("RGB", (1230, 990), (26, 28, 30))
        for i, (name, n, pic) in enumerate(samples[start : start + 9]):
            draw = ImageDraw.Draw(pic, "RGBA")
            for x in range(0, W, 50):
                draw.line((x, 0, x, H - 1), (255, 255, 255, 56))
                draw.text((x + 2, 1), str(x), fill="yellow", stroke_fill="black", stroke_width=1)
            for y in range(50, H, 50):
                draw.line((0, y, W - 1, y), (255, 255, 255, 56))
                draw.text((2, y), str(y), fill="yellow", stroke_fill="black", stroke_width=1)
            x, y = 410 * (i % 3), 330 * (i // 3)
            grid.paste(pic, (x, y))
            ImageDraw.Draw(grid).text((x + 3, y + 303), f"{name}, {n} conditions", fill="white")
        grid.save(folder / f"contact-{year}-{start // 9}.jpg", quality=95)
    print("Previewed", year, len(samples), flush=True)


OUTLINES = "679969cf21809cf33d74448bd6118eb37191b0016ad4bd8ec371aa24f4ce2336"


def zones(rows):
    occupied = np.zeros((H, W), np.uint8)
    for name, subject, *coords in rows:
        require(name in LABELS and isinstance(subject, str) and subject, "Bad label")
        mask = np.zeros_like(occupied)
        if isinstance(coords[0], int):
            a, b, c, d = coords
            require(0 <= a < c <= W and 0 <= b < d <= H, "Outside rectangle")
            mask[b:d, a:c] = 1
        else:
            require(
                len(coords) >= 3 and all(0 <= x < W and 0 <= y < H for x, y in coords), "Outside polygon"
            )
            cv.fillPoly(mask, [np.asarray(coords, np.int32)], 1)
        require(
            not (mask & occupied).any() and 120 <= mask.sum() < 96000,
            "Overlapping, tiny or full-image surface",
        )
        occupied |= mask
        yield name, np.flatnonzero(mask)


def labels(plan):
    path = Path(__file__).with_name("loki-highlight-regions.json")
    require(sha(path.read_bytes().replace(b"\r\n", b"\n")) == OUTLINES, "Changed regions")
    annotations = read(path)["captures"]
    require(
        set(annotations) == {s for names in plan["collections"].values() for s in names},
        "Missing captures",
    )
    return annotations


def highlight_only(old, net):
    before = old.copy()
    updated = old.copy()
    updated[:, 2] = net[:, 2]
    ix = [0, 1, 3, 4]
    require(
        np.array_equal(before[:, ix], updated[:, ix]) and expected_bounds(updated),
        "Changed protected values",
    )
    return updated


def group(key):
    return re.sub(r"[0-9]+$", "", key.lower())


def mean_family(values, scenes):
    by_scene = defaultdict(list)
    for score, name in zip(values, scenes, strict=True):
        by_scene[str(name)].append(score)
    by_group = defaultdict(list)
    for name, data in by_scene.items():
        by_group[group(name)].append(np.mean(data, axis=0))
    return {k: np.mean(v, axis=0) for k, v in by_group.items()}


def gains(data):
    # Rows contain MAE then pinball, columns reference and frozen revision.
    m = np.mean(list(data.values()), axis=0)
    return gain(m[:, 1], m[:, 0])


def breakdown(data):
    g = gains(data)
    return {"families": len(data), "maeGainPct": rnd(g[0]), "pinballGainPct": rnd(g[1])}


def external_scores(bands, truth, scenes, materials, years, zone_count, plan):
    cfg = plan["gates"]
    # Rows, quantiles, baseline/candidate. A scene can have many light sources.
    error = np.asarray(truth)[:, None, None] - bands
    absolute = np.abs(error[:, 1])
    q = np.asarray(Q)[None, :, None]
    pin = np.maximum(q * error, (q - 1) * error).mean(axis=1)
    losses = np.stack([absolute, pin], axis=1)
    all_groups = mean_family(losses, scenes)
    total = gains(all_groups)
    era = {}
    for series in cfg["eras"]:
        mask = np.isin(years, series)
        subset = mean_family(losses[mask], scenes[mask])
        require(len(subset) > 0, "Missing era")
        era["/".join(map(str, series))] = breakdown(subset)
    detail = {}
    for key in sorted(set(materials)):
        mask = materials == key
        detail[str(key)] = breakdown(mean_family(losses[mask], scenes[mask]))
    common = [v["maeGainPct"] for v in detail.values() if v["families"] >= cfg["materialMinFamilies"]]
    n = len(all_groups)
    improved = sum(v[0, 0] > v[0, 1] for v in all_groups.values())
    rng = np.random.default_rng(cfg["seed"])
    sample = rng.integers(0, n, (cfg["bootstrap"], n))
    stats = np.array([all_groups[k][0] for k in sorted(all_groups)])[sample].mean(axis=1)
    interval = np.percentile(gain(stats[:, 1], stats[:, 0]), [2.5, 97.5])
    m = np.mean(list(all_groups.values()), axis=0)
    checks = {
        "enoughFamilies": n >= cfg["minFamilies"],
        "enoughZones": zone_count >= cfg["minZones"],
        "mean": total[0] >= cfg["minMeanGainPct"],
        "positiveShare": improved / n >= cfg["minPositiveShare"],
        "era": min(v["maeGainPct"] for v in era.values()) >= cfg["minEraGainPct"],
        "commonMaterials": bool(common) and min(common) >= cfg["minMaterialGainPct"],
        "pinball": total[1] >= cfg["minPinballGainPct"],
        "pairedBootstrap": interval[0] > cfg["minLower95Pct"],
    }
    return {
        **breakdown(all_groups),
        "eligibleZones": zone_count,
        "inputs": len(bands),
        "eligibleCaptures": len(set(scenes)),
        "positiveFamilies": int(improved),
        "confidence95Pct": np.round(interval, 6).tolist(),
        "baselineMAE": rnd(m[0, 0]),
        "candidateMAE": rnd(m[0, 1]),
        "baselinePinball": rnd(m[1, 0]),
        "candidatePinball": rnd(m[1, 1]),
        "byEra": era,
        "byMaterial": detail,
        "byFamilyGainPct": {k: rnd(gain(v[0, 1], v[0, 0])) for k, v in all_groups.items()},
        "gates": {k: bool(v) for k, v in checks.items()},
        "passed": all(checks.values()),
    }


def development(base):
    d = dataset(base)
    old, _ = predictions(base, d, "prior")
    neural, _ = predictions(base, d, "net-1.7.0")
    pred = highlight_only(old, old + 0.65 * (neural - old))
    a, b = [metrics(d, x) for x in (old, pred)]
    return {
        "scope": "Training buildings only. Used to propose this candidate.",
        "unchangedOutputs": [0, 1, 3, 4],
        "changedOutput": 2,
        "rows": len(old),
        "maeGainPct": rnd(gain(b["mae"][2], a["mae"][2])),
        "pinballGainPct": rnd(gain(b["pinball"][2], a["pinball"][2])),
        "baselineCoverage": rnd(a["coverage"][2]),
        "candidateCoverage": rnd(b["coverage"][2]),
        "byBuildingGainPct": {
            str(k): rnd(gain(v[0][2], a["each"][k][0][2])) for k, v in b["each"].items()
        },
    }


def check_objects(base, sha256):
    olat = read(base / "objects-report.json")
    require(
        olat["weightSHA256"] == sha256 and olat["targets"][2] == "highlightSpan",
        "Wrong shared diagnostic",
    )
    return {
        "sharedDiagnostic": True,
        "usableObjects": olat["usableObjects"],
        "maeGainPct": olat["gainPct"][2],
        "pinballGainPct": olat["pinballGainPct"][2],
        "passed": olat["usableObjects"] >= 7 and min(olat["gainPct"][2], olat["pinballGainPct"][2]) >= -4,
    }


def score(base):
    # Score each independent data source only once. The report builder joins
    # both sealed results, even if the sources become available out of order.
    dest = base / "highlight-report.json"
    require(not dest.exists(), "Already sealed")
    plan = config(base)
    data = labels(plan)
    net = read(base / "candidate.json")
    final = read(base / "final.json")
    sha256 = digest(base / "candidate.json")
    require(
        net["version"] == "1.7.0" and net["blend"] == 0.65 and sha256 == final["candidate"],
        "Unexpected weights",
    )
    require(net["baseline"] == digest(MODELS / "loki.json") and final["sizePassed"], "Wrong release")
    require(final["selection"] == digest(base / "selection.json"), "Changed selection")
    records = manifest(base)
    seen = set()
    rows, truth, scenes, years, kinds = [], [], [], [], []
    used = set()
    conditions = {}
    all_zones = 0
    for y, name, paths in captures(base, plan):
        photos = frames(y, name, paths)
        conditions[name] = len(photos)
        gray = {}
        for light, (token, rgb) in photos.items():
            require(token not in seen, "Repeated frame")
            seen.add(token)
            gray[light] = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        for i, (label, loc) in enumerate(zones(data[name])):
            all_zones += 1
            measured = {k: pair_targets(image, loc)[0] for k, image in gray.items()}
            for light, (_, image) in photos.items():
                v = row_features(image, loc, label)
                if v is not None:
                    rows.append(v)
                    truth.append(float(np.median([z for k, z in measured.items() if k != light])))
                    scenes.append(name)
                    kinds.append(label)
                    years.append(y)
                    used.add((name, i))
    old, all_targets = estimate(rows, net)
    revised = highlight_only(old, all_targets)
    bands = np.stack([old[:, 2], revised[:, 2]], axis=2)
    field = external_scores(
        bands,
        np.asarray(truth),
        np.asarray(scenes),
        np.asarray(kinds),
        np.asarray(years),
        len(used),
        plan,
    )
    report = {
        "branch": "Loki",
        "version": PROGRAM,
        "protocol": LOCK,
        "outlines": OUTLINES,
        "baseline": TREE,
        "model": sha256,
        "manifest": digest(base / "highlight-manifest.json"),
        "assets": len(records),
        "bytes": sum(r["bytes"] for r in records),
        "captures": len(conditions),
        "conditions": conditions,
        "photos": len(seen),
        "zones": all_zones,
        "development": development(base),
        "heldOut": field,
    }
    write(dest, report)
    print(
        "Independent highlight transfer",
        field["maeGainPct"],
        field["gates"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preview", "score"))
    p.add_argument("base", type=Path)
    p.add_argument("--year", type=int, choices=(2005, 2006, 2014, 2021))
    a = p.parse_args()
    if a.mode == "preview":
        preview(a.base, a.year)
    else:
        require(a.year is None, "Must score all collections")
        score(a.base)


if __name__ == "__main__":
    main()
