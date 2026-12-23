"""Second source-lamp panel with prespecified, varying contamination levels."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from loki_fresh_data import digest, read, require, write
from loki_guard_fit import LOCK, locked
from loki_sampling_collect import (
    FIT,
    allowed,
    backend,
    bootstrap,
    config,
    cv,
    inputs,
    limits,
    memory,
    neighbors,
    output,
    prefixes,
    select,
    support,
)

EXPECTED = "61aedb6005d98fede619b193e1216a3faa01e5f7599ee6465d7b2a4e591ec8eb"


def ready(base):
    locked(base)
    require(digest(base / "guard" / "models.json") == EXPECTED, "Use the published fold models")


def shifted(base, b, plan):
    require(b in FIT, "Unauthorized training source")
    t = allowed(base, b, plan, ["label", "q", "patch", "p", "view"])
    earlier = select(b, t, plan)
    selected = {}
    for key, (j, _) in earlier.items():
        choices = np.unique(t["view"][t["scene"] == key])
        require(choices[0] == j and len(choices) >= 2, "Second source lamp not available")
        view = int(choices[1])
        idx = np.flatnonzero((t["scene"] == key) & (t["view"] == view))
        selected[key] = (view, idx)
    return t, selected


def level(scene, label, part):
    key = f"{LOCK}/{scene}/{label}/{part}".encode()
    return 500 + int.from_bytes(sha256(key).digest()[:8], "big") % 2501


def population(scene, rgb, mat, cert, keys, groups, clean, plan):
    flat = rgb.reshape(-1, 3)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).ravel()
    out = []
    excluded = 0
    for (label, part), a, near in neighbors(groups, rgb.shape[1], rgb.shape[0], plan):
        if len(near) < round(len(a) * 3 / 7):
            excluded += 1
            continue
        bp = level(scene, label, part)
        i, values = clean[label, part]
        material = keys.index(label) if label in keys else -1
        count = round(len(a) * bp / (10000 - bp))
        require(0 < count <= len(near), "Insufficient area")
        conditions = [
            support(flat, gray, mat.ravel(), cert.ravel(), ids, material, plan)
            for ids in (a, np.concatenate([a, near[:count]]))
        ]
        require(conditions[0]["whole"] == values, "Clean input drift")
        out.append({"label": label, "index": i, "bp": bp, "levels": conditions})
    return {"rows": out, "excluded": excluded}


def header(b, scene, view, code):
    return {"building": b, "scene": scene, "view": view, "backend": code, "plan": LOCK, "folds": EXPECTED}


def collect(base, archives):
    plan = config(base)
    ready(base)
    folder = base / "guard"
    require(not (folder / "review.json").exists(), "Review already sealed")
    if memory() < 7:
        raise SystemExit("Paused to preserve available system RAM")
    model = bootstrap()
    import torch
    from inference import model_path
    from labels import MATERIAL_KEYS

    limits(torch, 6.0, 3500)
    require(digest(model_path("material")) == plan["dmsSha256"], "Different DMS")
    marker = backend()
    with ZipFile(archives / "train.zip") as z:
        for building in FIT:
            table, chosen = shifted(base, building, plan)
            names = prefixes(z, building, chosen)
            for i, (key, (view, idx)) in enumerate(chosen.items(), 1):
                dest = output(folder, building, key)
                fixed = header(building, key, view, marker)
                if dest.exists():
                    require(read(dest)["header"] == fixed, "Previous capture differs")
                    continue
                limits(torch, gpu_floor=3000 if model.dms is None else 2680)
                rgb, groups, clean = inputs(z, fixed, table, idx, names[key])
                mat, confidence = model.material(rgb)
                limits(torch)
                require(model.devices() == {"material": "CUDA"}, "Only the default CUDA DMS may run")
                record = population(key, rgb, mat, confidence, MATERIAL_KEYS, groups, clean, plan)
                require(backend() == marker, "Changed inference code")
                dest.parent.mkdir(parents=True, exist_ok=True)
                peak = round(torch.cuda.max_memory_reserved() / 2**20)
                write(dest, {"header": fixed, "peakMiB": peak, **record})
                if i % 50 == 0:
                    print("Captured", building, i, "of", len(chosen), "peak MiB", peak, flush=True)
            print("Complete", building, len(chosen), flush=True)


def shifted_rows(base):
    plan = config(base)
    folder = base / "guard"
    code = backend()
    items = []
    cameras = 0
    peak = 0
    empty = 0
    excluded = 0
    for building in FIT:
        table, chosen = shifted(base, building, plan)
        for key, (view, idx) in chosen.items():
            record = read(output(folder, building, key))
            require(record["header"] == header(building, key, view, code), "Wrong lamp or code")
            cameras += 1
            peak = max(peak, record["peakMiB"])
            excluded += record["excluded"]
            empty += int(not record["rows"])
            seen = set()
            for row in record["rows"]:
                i = row["index"]
                require(
                    i in idx and i not in seen and row["label"] == table["label"][i], "Foreign source"
                )
                seen.add(i)
                target = table["p"][i].tolist()
                require(row["levels"][0]["whole"] == target, "Changed source quantiles")
                require(
                    row["bp"] == level(key, row["label"], int(table["patch"][i])), "Changed contamination"
                )
                for pct, condition in zip((0.0, row["bp"] / 100), row["levels"], strict=True):
                    require(
                        condition["eligible"] or condition["whole"] == condition["selected"],
                        "No fallback",
                    )
                    items.append(
                        {
                            "building": building,
                            "camera": cameras,
                            "record": i,
                            "level": pct,
                            "label": row["label"],
                            "scene": table["q"][i, :6].tolist(),
                            "clean": target,
                            **condition,
                        }
                    )
    require(items and peak <= 1000 and len(items) % 2 == 0, "Missing rows or GPU reserve failed")
    data = {k: np.asarray([r[k] for r in items]) for k in items[0]}
    require(np.isfinite(data["signals"]).all(), "Nonfinite signals")
    info = {
        "sourceFrames": cameras,
        "noEligibleTargetFrames": empty,
        "targets": len(items) // 2,
        "cases": len(items),
        "active": int(data["eligible"].sum()),
        "allocatorPeakMiB": peak,
        "excludedForThirtyPercent": excluded,
    }
    return data, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("archives", type=Path)
    args = p.parse_args()
    collect(args.base, args.archives)
