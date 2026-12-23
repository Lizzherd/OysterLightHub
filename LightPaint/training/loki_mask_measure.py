"""Mask-only source measurements from the original MIT training split.

Keep only statistics. Decode no response images, previous validation photos,
personal photos or held-out test sets. The source table is separate from all
target labels and stores one record per pre-existing training observation.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from loki import HERE
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_samples import HEIGHT, WIDTH, components, frame_terms, region
from loki_fresh_samples import LOCK as SAMPLE_LOCK
from loki_robust_fit import LOCK as PREVIOUS
from loki_samples import cv, directions, find_scenes, masks, np, scene_key

LOCK = "940df67e904a890eee332733ab4632d42e8e375410bd9d945835d9d5e7a75e3a"
PLAN = HERE / "loki-mask-plan.json"


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed mask study")
    if base is not None:
        dest = base / PLAN.name
        if not dest.exists():
            dest.write_bytes(raw)
        require(sha(dest.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different mask study")
    plan = read(PLAN)
    require(plan["previousLock"] == PREVIOUS, "Wrong development protocol")
    return plan


def graph(positions, width, height):
    """Ordered indices into the selected pixels, with no off-mask edge."""
    require(
        positions.ndim == 1
        and len(positions) > 0
        and np.issubdtype(positions.dtype, np.integer)
        and (np.diff(positions.astype(np.int64)) > 0).all()
        and positions[0] >= 0
        and positions[-1] < width * height,
        "Invalid selected pixels",
    )
    y, x = np.divmod(positions, width)
    u, v = x - x.min() + 1, y - y.min() + 1
    grid = np.zeros((v.max() + 2, u.max() + 2), np.int32)
    idx = np.arange(len(positions), dtype=np.int32)
    grid[v, u] = idx + 1
    right = grid[v, u + 1] - 1
    below = grid[v + 1, u] - 1
    return np.concatenate((idx[right >= 0], idx[below >= 0])), np.concatenate(
        (right[right >= 0], below[below >= 0])
    )


def local(rgb, gray, positions, links):
    """The only color and spatial reads are from pixels inside this mask."""
    values = gray.reshape(-1)[positions].astype(np.int16)
    color = rgb.reshape(-1, 3)[positions].astype(np.int16)
    chroma = np.ptp(color, axis=1)
    rb = color[:, 0] - color[:, 2]
    p05, p10, p25, p50, p75, p90, p95, p99 = np.percentile(values, [5, 10, 25, 50, 75, 90, 95, 99])
    region_luma = np.asarray([p10, p50, p90]).round(1)
    hi = values >= p90
    c50, c90 = np.percentile(chroma, [50, 90])
    tone = np.median(rb)
    result = [
        p05,
        p25,
        p75,
        p95,
        p99,
        p95 - p50,
        p95 - p90,
        p99 - p95,
        p90 - p75,
        p75 - p50,
        p50 - p25,
        p10 - p05,
        (p95 - p90) / (10 + p90 - p50),
        (p95 + p05 - 2 * p50) / (10 + p95 - p05),
        values.mean() - p50,
        values.std(),
        (values >= 240).mean(),
        (values >= 250).mean(),
        (values > p50 + 32).mean(),
        (values >= p95).mean(),
        c50,
        c90,
        chroma.std(),
        tone,
        np.median(chroma[hi]) - c50,
        np.median(rb[hi]) - tone,
    ]
    u, v = links
    if len(u):
        contrast = np.abs(values[u] - values[v])
        either = hi[u] | hi[v]
        boundary = hi[u] ^ hi[v]
        g50, g90, g99 = np.percentile(contrast, [50, 90, 99])
        result.extend(
            [
                contrast.mean(),
                g50,
                g90,
                g99,
                (contrast > 24).mean(),
                either.mean(),
                boundary.mean(),
                contrast[boundary].mean() if boundary.any() else 0,
                contrast[~either].mean() if not either.all() else 0,
                g90 / (10 + p95 - p05),
            ]
        )
    else:
        result.extend([0.0] * 10)
    return region_luma, np.asarray(result, dtype=float)


def invariance(plan):
    """Same connected material after changing context, holes and raster width."""
    rng = np.random.default_rng(8129)
    rgb = rng.integers(0, 256, size=(72, 82, 3), dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[9:39, 17:57] = True
    mask[15:36, 22:36] = False
    mask[18:27, 45:] = False
    yy, xx = np.nonzero(mask)
    reference = None
    for h, w, b, a in ((72, 82, 0, 0), (65, 85, 5, 7), (90, 70, -9, -17)):
        image = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        image[yy + b, xx + a] = rgb[mask]
        pos = (yy + b) * w + xx + a
        luma, feature = local(image, cv.cvtColor(image, cv.COLOR_RGB2GRAY), pos, graph(pos, w, h))
        combined = np.concatenate((luma, feature))
        if reference is None:
            reference = combined
        require(
            len(feature) == len(plan["maskFeatures"]) and np.array_equal(reference, combined),
            "Outside pixels or placement affected a measurement",
        )
    return True


def prepare(base, archives):
    plan = config(base)
    cv.setNumThreads(1)
    require(invariance(plan), "Broken mask invariance")
    info = read(base / "components.json")
    source = base / "mit.npz"
    require(
        info["protocol"] == SAMPLE_LOCK and info["samples"] == digest(source),
        "Changed source observations",
    )
    with np.load(source, allow_pickle=False) as z:
        d = {k: z[k] for k in ("scene", "building", "view", "patch", "label", "p", "q", "geo")}
    require(len(d["scene"]) == 58237 and np.isin(d["view"], range(5)).all(), "Changed source rows")
    rows = defaultdict(lambda: defaultdict(list))
    for i, (camera, light) in enumerate(zip(d["scene"], d["view"], strict=True)):
        rows[camera][int(light)].append(i)
    found, _ = find_scenes(archives, "train", train_only=True)
    require(
        len(found) == 822 and set(rows) <= {scene_key(k[-1]) for k in found}, "Wrong original train split"
    )
    values = np.full((len(d["scene"]), len(plan["maskFeatures"])), np.nan)
    images = cameras = surfaces = 0
    with ZipFile(archives / "train.zip") as archive:
        for _, split, building, prefix in found:
            key = scene_key(prefix)
            if key not in rows:
                continue
            require(split == "train", "Non-training camera")
            meta = json.loads(archive.read(prefix + "meta.json"))
            parts = components(masks(archive.read(prefix + "materials_mip2.png"), meta))
            nodes = {k: (pos, graph(pos, WIDTH, HEIGHT), region(pos)) for k, pos in parts.items()}
            sources, _ = directions(key)
            for j, ids in rows[key].items():
                raw = archive.read(prefix + f"dir_{sources[j]}_mip2.jpg")
                image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_REDUCED_COLOR_4)
                rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
                gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
                require(
                    gray.shape == (HEIGHT, WIDTH) and np.all(d["q"][ids] == frame_terms(rgb)),
                    "Unexpected image",
                )
                require(
                    len(nodes) == len(ids) and np.all(d["building"][ids] == building), "Missing region"
                )
                for i in ids:
                    pos, links, geo = nodes[d["label"][i], d["patch"][i]]
                    require(
                        np.array_equal(d["geo"][i], geo) and np.isnan(values[i]).all(),
                        "Different component",
                    )
                    p, values[i] = local(rgb, gray, pos, links)
                    require(np.array_equal(p, d["p"][i]), "Changed local luminance")
                images += 1
            cameras += 1
            surfaces += len(nodes)
            if cameras % 100 == 0:
                print(
                    "Measurements",
                    cameras,
                    "cameras",
                    images,
                    "input photos",
                    surfaces,
                    "patches",
                    flush=True,
                )
    require(
        cameras == len(rows) == 806 and surfaces == 11676 and np.isfinite(values).all(),
        "Incomplete source table",
    )
    receipt = {
        "plan": LOCK,
        "samples": info["samples"],
        "images": images,
        "cameras": cameras,
        "patches": surfaces,
        "observations": len(values),
        "columns": values.shape[1],
    }
    return values, receipt


def measurements(base):
    plan = config(base)
    receipt = read(base / "mask-measurements.json")
    data = base / "mask-measurements.npy"
    require(
        receipt["plan"] == LOCK
        and receipt["samples"] == read(base / "components.json")["samples"]
        and receipt["digest"] == digest(data),
        "Changed measurements",
    )
    values = np.load(data, allow_pickle=False)
    require(
        values.shape == (58237, len(plan["maskFeatures"])) and np.isfinite(values).all(),
        "Bad source table",
    )
    return values, receipt


def run(base, archives):
    receipt = base / "mask-measurements.json"
    data = base / "mask-measurements.npy"
    if not receipt.exists():
        values, meta = prepare(base, archives)
        tmp = data.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, values, allow_pickle=False)
        tmp.replace(data)
        write(receipt, {**meta, "digest": digest(data)})
    _, summary = measurements(base)
    print({k: summary[k] for k in ("cameras", "images", "patches", "observations", "columns")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("archives", type=Path)
    args = parser.parse_args()
    run(args.base, args.archives)
