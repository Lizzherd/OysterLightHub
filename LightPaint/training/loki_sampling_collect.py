"""Collect joined-material observations with frozen DMS and permitted source frames.

The private numerical records have one clean region and two mixtures per
eligible connected component. They never include any lighting targets.
"""

import argparse
import json
import struct
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from loki import HERE, LABELS, MODELS
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_samples import components, frame_terms
from loki_projected_capture import APOLLO, bootstrap, memory
from loki_samples import cv, directions, masks, scene_key

LOCK = "6f98f25cc7bb725802fe7d484c410a54044642aa4677a6480d3cb92cbe8d1503"
PLAN = HERE / "loki-sampling-plan.json"
FIT = ("fulkerson", "memorial", "state", "summer", "willow")
REVIEW = "kingston"
BLOCKS = {
    "fulkerson": [15739, 18820],
    "memorial": [0, 2245],
    "state": [40332, 42887],
    "summer": [42887, 47442],
    "willow": [47442, 58237],
    "kingston": [18820, 29276],
}


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed sampling study")
    plan = read(PLAN)
    require(
        plan["fit"] == list(FIT) and plan["review"] == REVIEW and plan["directory"] == BLOCKS,
        "Split mismatch",
    )
    require(digest(MODELS / "loki.json") == plan["lightingSha256"], "Changed baseline")
    if base is not None:
        dest = base / PLAN.name
        if not dest.exists():
            dest.write_bytes(raw)
        require(sha(dest.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different local plan")
    return plan


def sliced(filename, field, low, high):
    """Read an entire field only for the contiguous authorized row block."""
    with ZipFile(filename) as z:
        f = z.getinfo(field + ".npy")
        require(
            f.compress_type == ZIP_STORED and not f.flag_bits & 1, "Uncompressed numeric cache required"
        )
        with filename.open("rb") as buf:
            buf.seek(f.header_offset)
            header = buf.read(30)
            require(header[:4] == b"PK\x03\x04", "Wrong ZIP header")
            a, b = struct.unpack_from("<HH", header, 26)
            require(buf.read(a) == f.filename.encode("ascii"), "Different column")
            buf.seek(b, 1)
            start = buf.tell()
            require(np.lib.format.read_magic(buf) == (1, 0), "Unexpected NumPy header")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(buf)
            require(
                not dtype.hasobject
                and dtype.kind in "ifU"
                and not fortran
                and shape[0] == 58237
                and 0 <= low < high <= shape[0],
                "Unsafe input array",
            )
            width = dtype.itemsize * int(np.prod(shape[1:]))
            require(
                0 < width <= 1024 and buf.tell() - start + width * shape[0] == f.file_size,
                "Wrong column stride",
            )
            buf.seek(low * width, 1)
            return np.frombuffer(buf.read((high - low) * width), dtype=dtype).reshape(
                high - low, *shape[1:]
            )


def allowed(base, building, plan, columns):
    require(building in BLOCKS, "Unauthorized building")
    path = base / "mit.npz"

    def column(k):
        return sliced(path, k, *BLOCKS[building])

    require(set(column("building")) == {building}, "Unexpected source building")
    keys = column("scene")
    require(sha(keys.tobytes()) == plan["cameraOrder"][building], "Camera order changed")
    return {"scene": keys, **{k: column(k) for k in columns}}


def select(building, table, plan):
    require(building in BLOCKS, "Wrong collection")
    first = {}
    for i, (key, view) in enumerate(zip(table["scene"], table["view"], strict=True)):
        if str(key).startswith(plan["pilot"]):
            continue
        require(0 <= view < 5, "View is not a source")
        if key not in first or view < first[key]:
            first[key] = int(view)
    keys = sorted(first)[plan["excludeFirst"] :]
    selected = {
        str(s): (first[s], np.flatnonzero((table["scene"] == s) & (table["view"] == first[s])))
        for s in keys
    }
    require(all(len(idx) > 0 for _, idx in selected.values()), "Empty selected source")
    return selected


def prefixes(z, building, selected):
    require(building in BLOCKS, "Wrong archive filter")
    start = "14n_" if building == "memorial" else building + "_"
    found = {}
    for name in z.namelist():
        if name.startswith(start) and name.endswith("/meta.json"):
            key = scene_key(name[:-9])
            if key in selected:
                found[key] = name[:-9]
    require(set(found) == set(selected), "Missing authorized source")
    return found


def neighbors(groups, width, height, plan):
    """Attach the nearest pixels of one other material to a known region."""
    keys = sorted(groups)
    ids = np.zeros(width * height, np.int32)
    for index, k in enumerate(keys, 1):
        ids[groups[k]] = index
    for k in keys:
        a = groups[k]
        if not plan["minArea"] <= len(a) <= plan["maxArea"]:
            continue
        raw = np.ones_like(ids, dtype=np.uint8)
        raw[a] = 0
        distance = cv.distanceTransform(raw.reshape(height, width), cv.DIST_L1, 3).ravel()
        counts = np.bincount(ids[distance <= plan["maxDistance"]], minlength=1 + len(keys))
        counts[0] = 0
        for i, name in enumerate(keys, 1):
            if name[0] == k[0]:
                counts[i] = 0
        index = int(np.argmax(counts))
        if not index or counts[index] < round(len(a) / 3):
            continue
        loc = np.flatnonzero((ids == index) & (distance <= plan["maxDistance"]))
        near = loc[np.argsort(distance[loc], kind="stable")]
        yield k, a, near


def support(rgb, gray, mat, confidence, positions, label, plan):
    ids = mat[positions]
    chosen = ids == label
    count = int(chosen.sum())

    def q(pixels):
        return np.percentile(gray[pixels], [10, 50, 90]).round(1)

    whole = q(positions)
    same = positions[chosen]
    enough = count >= plan["minSupport"] and 2 * count > len(positions)
    subset = q(same) if enough else whole
    delta = subset - whole
    distance = (
        float(np.mean(np.abs(np.mean(rgb[same], axis=0) - np.mean(rgb[positions], axis=0))))
        if enough
        else 0
    )
    features = [
        count / len(positions),
        float(confidence[same].mean()) if count else 0,
        *delta.tolist(),
        *np.abs(delta).tolist(),
        float(whole[2] - whole[0]),
        float(subset[2] - subset[0]),
        distance,
        float(np.log(len(positions))),
    ]
    require(len(features) == len(plan["signals"]) and np.isfinite(features).all(), "Unsupported signal")
    return {"eligible": enough, "whole": whole.tolist(), "selected": subset.tolist(), "signals": features}


def controls(rgb, mat, cert, keys, parts, clean, plan):
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).ravel()
    flat = rgb.reshape(-1, 3)
    out = []
    for (label, part), a, near in neighbors(parts, rgb.shape[1], rgb.shape[0], plan):
        require(label in LABELS, "Unknown target class")
        # Some MIT categories have no DMS equivalent. They have no support
        # and must stay in the denominator with whole-region fallback.
        material_id = keys.index(label) if label in keys else -1
        row = clean[label, part]
        examples = []
        for proportion in plan["percent"]:
            n = round(len(a) * proportion / (100 - proportion))
            mixture = np.concatenate([a, near[:n]])
            require(len(mixture) == len(a) + n, "Too few neighbors")
            examples.append(support(flat, gray, mat.ravel(), cert.ravel(), mixture, material_id, plan))
        require(examples[0]["whole"] == row[1], "Clean-region mismatch")
        out.append({"index": row[0], "label": label, "levels": examples})
    return out


def backend():
    from loki_apollo import signature

    return signature(
        [
            APOLLO / name
            for name in ("inference.py", "labels.py", "apollo_compute.py", "models.json", "registry.py")
        ]
        + [
            HERE / name
            for name in ("loki_samples.py", "loki_fresh_samples.py", "loki_projected_capture.py")
        ]
    )


def limits(torch, minimum=5.4, gpu_floor=2680):
    if memory() < minimum or torch.cuda.mem_get_info()[0] < gpu_floor * 2**20:
        raise SystemExit("Paused to preserve RAM or GPU headroom. Resume with the same command.")


def mode(base, phase):
    require(phase in ("fit", "review"), "Unknown stage")
    folder = base / "sampling"
    if phase == "review":
        require(
            (folder / "fit.json").is_file() and (folder / "frozen.json").is_file(),
            "Freeze both candidates first",
        )
        require(
            digest(folder / "fit.json") == read(folder / "frozen.json")["fit"], "Frozen model changed"
        )
        return (REVIEW,)
    return FIT


def inputs(z, header, t, indices, prefix):
    scene = header["scene"]
    require(scene_key(prefix) == scene, "Wrong camera")
    meta = json.loads(z.read(prefix + "meta.json"))
    require(meta["building"] == header["building"] and meta["building"] in BLOCKS, "Building drift")
    groups = components(masks(z.read(prefix + "materials_mip2.png"), meta))
    clean = {(str(t["label"][i]), int(t["patch"][i])): (int(i), t["p"][i].tolist()) for i in indices}
    require(groups.keys() == clean.keys(), "Changed connected components")
    src, _ = directions(scene)
    image = src[header["view"]]
    data = z.read(prefix + f"dir_{image}_mip2.jpg")
    rgb = cv.cvtColor(
        cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_REDUCED_COLOR_4), cv.COLOR_BGR2RGB
    )
    require(
        rgb.shape == (250, 375, 3) and frame_terms(rgb) == t["q"][indices[0]].tolist(),
        "Source disagreement",
    )
    return rgb, groups, clean


def output(base, building, key):
    require(
        building in BLOCKS and len(key) == 64 and all(c in "0123456789abcdef" for c in key),
        "Unrecognized source",
    )
    return base / "sampling" / building / (key + ".json")


def collect(base, archives, phase):
    plan = config(base)
    buildings = mode(base, phase)
    if memory() < 7:
        raise SystemExit("Paused for available memory")
    model = bootstrap()
    import torch
    from inference import model_path
    from labels import MATERIAL_KEYS

    limits(torch, 6, 3500)
    require(digest(model_path("material")) == plan["dmsSha256"], "Different DMS")
    marker = backend()
    with ZipFile(archives / "train.zip") as z:
        for building in buildings:
            table = allowed(base, building, plan, ["label", "view", "patch", "q", "p"])
            chosen = select(building, table, plan)
            names = prefixes(z, building, chosen)
            count = 0
            for i, (key, (view, idx)) in enumerate(chosen.items(), 1):
                dest = output(base, building, key)
                header = {
                    "building": building,
                    "scene": key,
                    "view": view,
                    "backend": marker,
                    "plan": LOCK,
                }
                if dest.exists():
                    cached = read(dest)
                    require(cached["header"] == header, "Previous capture differs")
                    count += len(cached["rows"])
                    continue
                limits(torch, gpu_floor=3000 if model.dms is None else 2680)
                rgb, groups, clean = inputs(z, header, table, idx, names[key])
                mat, confidence = model.material(rgb)
                limits(torch)
                require(model.devices() == {"material": "CUDA"}, "Only default CUDA DMS may run")
                rows = controls(rgb, mat, confidence, MATERIAL_KEYS, groups, clean, plan)
                count += len(rows)
                require(backend() == marker, "Backend changed during data collection")
                dest.parent.mkdir(parents=True, exist_ok=True)
                peak = round(torch.cuda.max_memory_reserved() / 2**20)
                write(dest, {"header": header, "rows": rows, "peakMiB": peak})
                if i % 25 == 0:
                    print(phase, building, i, len(chosen), "GPU allocator peak", peak, flush=True)
            print("Complete", phase, building, len(chosen), "cameras", count, "targets", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "review"))
    p.add_argument("base", type=Path)
    p.add_argument("archives", type=Path)
    args = p.parse_args()
    collect(args.base, args.archives, args.phase)
