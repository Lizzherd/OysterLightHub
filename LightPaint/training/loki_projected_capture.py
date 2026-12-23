"""Audit Apollo's default overview and native-grid material masks for Loki.

Only the allowed training sources are decoded. The optional private cache
contains numerical summaries and features, never photographs or masks.
This measures operational behavior, not held-out predictive accuracy.
"""

import argparse
import base64
import ctypes
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
APOLLO = REPO / "Apollo"
LOCK = "db8b1aa150fcdf3ca314864a30b1912673d99b49f4d7d0e0c99f8d4beb99e6b6"
PLAN = HERE / "loki-projected-plan.json"


def bootstrap():
    # Local process only. Restrict CUDA use to the DMS material model.
    os.environ["OYSTER_APOLLO_DEVICE"] = "cuda"
    os.environ["OYSTER_APOLLO_LOW_MEMORY"] = "1"
    for key in (
        "OYSTER_PHLEGON_ADAPTER",
        "OYSTER_EOUS_ADAPTER",
        "OYSTER_APOLLO_BASELINE",
        "OYSTER_APOLLO_FACE_VIEWS",
        "OYSTER_AETHON_VERSION",
        "OYSTER_PYROIS_ADAPTER",
    ):
        os.environ.pop(key, None)
    sys.path.insert(0, str(APOLLO))
    import inference

    inference.THREADS = 2
    inference.compute.provider = lambda ort, force_cpu=False: inference.compute.CPU
    import torch

    torch.set_num_threads(2)
    if not inference.compute.cuda_room(2300):
        raise SystemExit("Paused for CUDA memory")
    torch.cuda.set_per_process_memory_fraction(
        1000 * 2**20 / torch.cuda.get_device_properties(0).total_memory
    )
    torch.cuda.reset_peak_memory_stats()
    return inference.Models()


def memory():
    if os.name == "nt":
        value = (ctypes.c_uint64 * 8)()
        value[0] = 64
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            raise SystemExit("Unable to verify available memory")
        return value[2] / 2**30
    import psutil

    return psutil.virtual_memory().available / 2**30


def resources(minimum=6.1):
    import torch

    if memory() < minimum or torch.cuda.mem_get_info()[0] < 1450 * 2**20:
        raise SystemExit("Paused to reserve memory. Reuse the command to resume.")


def config(base=None):
    from loki_fresh_data import read, require, sha

    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed projection study")
    if base is not None:
        dest = base / PLAN.name
        if not dest.exists():
            dest.write_bytes(raw)
        require(sha(dest.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different study")
    return read(PLAN)


def code():
    from loki_apollo import signature

    files = [
        APOLLO / k
        for k in (
            "inference.py",
            "labels.py",
            "regions.py",
            "apollo_compute.py",
            "tile_fusion.py",
            "tile_inference.py",
            "tile_votes.py",
            "models.json",
            "bridge.js",
            "aethon.py",
            "aethon_v12.py",
            "assets/aethon-v12.json",
        )
    ]
    files.extend(HERE.parent / "lib" / k for k in ("portrait.js", "surfaces.js", "loki.js"))
    files.extend(HERE / k for k in ("loki_apollo.py", "loki_mask_measure.py", "loki_fresh_samples.py"))
    return signature(files)


def select(base, archives, plan):
    from loki_fresh_data import digest, read, require
    from loki_samples import find_scenes, np, scene_key

    store = base / "mit.npz"
    require(digest(store) == read(base / "components.json")["samples"], "Feature checksum mismatch")
    with np.load(store, allow_pickle=False) as z:
        scenes, homes, views, terms = (z[k] for k in ("scene", "building", "view", "q"))
    files, _ = find_scenes(archives, "train", train_only=True)
    prefixes = {scene_key(s): (b, s) for _, part, b, s in files if part == "train"}
    require(len(prefixes) == 822, "Wrong training directory")
    ordered = {}
    for i, key in enumerate(scenes):
        if key[:16] == plan["pilot"]:
            continue
        require(homes[i] == prefixes[key][0] and 0 <= views[i] < 5, "Wrong camera split")
        if key not in ordered or views[i] < views[ordered[key]]:
            ordered[key] = i
    chosen = []
    for b in sorted(set(homes)):
        keys = sorted(s for s in ordered if prefixes[s][0] == b)
        for s in keys[: plan["perBuilding"]]:
            j = ordered[s]
            chosen.append((s, str(b), prefixes[s][1], int(views[j]), terms[j].tolist()))
    require(
        len(chosen) == 64 and len({x[0] for x in chosen}) == 64 and len({x[1] for x in chosen}) == 8,
        "Insufficient inputs",
    )
    return chosen


def js_usage(rgb, report, terms):
    from loki_apollo import RUNTIME
    from loki_samples import cv

    binary = cv.cvtColor(rgb, cv.COLOR_RGB2RGBA)
    payload = [
        {
            "pixels": base64.b64encode(binary).decode("ascii"),
            "q": terms,
            "report": {
                k: report[k] for k in ("version", "nodes", "materials", "refinement") if k in report
            },
        }
    ]
    js = RUNTIME.replace("checked.slice(0,6)", "checked")
    result = subprocess.run(
        ["node", "-e", js],
        input=json.dumps(payload, allow_nan=False).encode("utf8"),
        cwd=REPO,
        stdout=subprocess.PIPE,
        check=True,
        timeout=25,
    )
    return json.loads(result.stdout)[0]


def purity(gt, label, total, plan):
    from loki_samples import np

    valid = gt != 0
    n = int(valid.sum())
    share = float(np.sum(gt == label)) / n if n else None
    return {
        "pixels": total,
        "known": n,
        "eligible": n >= plan["minimumRegion"] and n >= total * plan["minimumCoverage"],
        "share": share,
    }


def observed(rgb, gray, terms, mask, key, truth, plan):
    from loki import LABELS
    from loki_fresh_samples import features, neighborhood, region
    from loki_mask_measure import graph, local
    from loki_samples import np

    positions = np.flatnonzero(mask.ravel())
    check = purity(truth[positions], LABELS.index(key) + 1, len(positions), plan)
    result = {"purity": check}
    if len(positions) >= plan["minimumRegion"]:
        links = graph(positions, rgb.shape[1], rgb.shape[0])
        luma, extra = local(rgb, gray, positions, links)
        values = luma.tolist()
        geo = region(positions)
        result.update(
            {
                "x": features(terms, values, key, geo, neighborhood(rgb, geo, values, terms)),
                "extra": extra.tolist(),
            }
        )
    return result


def measure(rgb, terms, report, truth, plan):
    from labels import MATERIAL_KEYS
    from loki_fresh_data import require
    from loki_samples import cv, np
    from tile_fusion import decode_report, project

    raw = decode_report(report)
    if "native" in report:
        native = decode_report(report["native"])
        require(
            native.shape[:2] == (1000, 1500) and np.array_equal(project(native, 375, 250), raw),
            "Native map did not project to the reported overview",
        )
    require(report["adapters"]["phlegonPixels"] == 0, "Unexpected calibration")
    uses = js_usage(rgb, report, terms)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    result = []
    masks = {}
    for used in uses:
        key = used["key"]
        if not used["used"]:
            continue
        node = report["nodes"][used["id"] - 1]
        owner = bool(node["parent"])
        mask = raw[:, :, int(owner)] == node["id"]
        require(
            node["kind"] in ("scene", "surface") and key not in masks and mask.any(), "Unexpected region"
        )
        require(
            np.array_equal(np.percentile(gray[mask], [10, 50, 90]).round(1), node["luma"]),
            "Wrong region luminance",
        )
        masks[key] = mask
        support = mask & (raw[:, :, 2] == MATERIAL_KEYS.index(key))
        kernel = np.ones((3, 3), np.uint8)
        erosion = cv.erode(mask.astype(np.uint8), kernel).astype(bool)
        dilation = cv.dilate(mask.astype(np.uint8), kernel).astype(bool)
        row = {"key": key, "kind": node["kind"], "median": node["luma"][1]}
        for tag, bits in (
            ("full", mask),
            ("eroded", erosion),
            ("dilated", dilation),
            ("matching", support),
        ):
            row[tag] = observed(rgb, gray, terms, bits, key, truth, plan)
        result.append(row)
    return {"regions": result, "fallback": len(uses) - len(result)}, masks


def capture(z, row, model, plan):
    from loki import LABELS
    from loki_fresh_data import require
    from loki_fresh_samples import frame_terms
    from loki_samples import cv, directions, masks, np
    from regions import scan
    from tile_fusion import run

    key, _, prefix, j, terms = row
    lights, _ = directions(key)
    buf = np.frombuffer(z.read(prefix + f"dir_{lights[j]}_mip2.jpg"), np.uint8)
    rgb = cv.cvtColor(cv.imdecode(buf, cv.IMREAD_REDUCED_COLOR_4), cv.COLOR_BGR2RGB)
    original = cv.cvtColor(cv.imdecode(buf, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
    require(
        terms == frame_terms(rgb) and rgb.shape == (250, 375, 3) and original.shape == (1000, 1500, 3),
        "Unexpected overview",
    )
    resources()
    report = scan(model, rgb)
    quick = deepcopy(report)
    resources()
    full = run(model, rgb, original, report, workers=1)
    resources(5.4)
    devices = model.devices()
    require(
        devices["material"] == "CUDA" and all(v == "CPU" for k, v in devices.items() if k != "material"),
        "Unexpected device fallback",
    )
    # The material labels become available only after predictions are complete.
    meta = json.loads(z.read(prefix + "meta.json"))
    gt = masks(z.read(prefix + "materials_mip2.png"), meta)
    truth = np.zeros(375 * 250, np.uint8)
    for label, pos in gt.items():
        if label in LABELS:
            truth[pos] = LABELS.index(label) + 1
    first, qa = measure(rgb, terms, quick, truth, plan)
    second, qb = measure(rgb, terms, full, truth, plan)
    paired = {}
    for k in sorted(set(qa) & set(qb)):
        overlap = int((qa[k] & qb[k]).sum())
        if overlap:
            paired[k] = float(overlap) / int((qa[k] | qb[k]).sum())
    return {
        "quick": first,
        "detailed": second,
        "overlap": paired,
        "tiles": full["refinement"]["tiles"],
        "devices": devices,
    }


def main(base, archives, maximum):
    if memory() < 8:
        raise SystemExit("Paused for RAM reserve")
    model = bootstrap()
    import torch
    from loki_fresh_data import read, require, write

    plan = config(base)
    signature = code()
    rows = select(base, archives, plan)
    workspace = base / "projected"
    workspace.mkdir(exist_ok=True)
    completed = 0
    with ZipFile(archives / "train.zip") as z:
        for i, row in enumerate(rows, 1):
            path = workspace / f"{i:02d}.json"
            header = {
                "plan": LOCK,
                "code": signature,
                "camera": row[0],
                "building": row[1],
                "light": row[3],
            }
            if path.exists():
                require(read(path)["header"] == header, "Changed projection code or camera")
                continue
            result = capture(z, row, model, plan)
            require(code() == signature, "Changed backend mid-run")
            peak = int(torch.cuda.max_memory_reserved() // 2**20)
            write(path, {"header": header, "peakMiB": peak, "result": result})
            completed += 1
            print(
                "Completed",
                i,
                "of 64, peak",
                peak,
                "MiB, available RAM",
                round(memory(), 1),
                "GiB",
                flush=True,
            )
            if maximum and completed >= maximum:
                return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("archives", type=Path)
    p.add_argument("--maximum", type=int, default=0)
    args = p.parse_args()
    main(args.base, args.archives, args.maximum)
