"""Single, preregistered panel of localized donor contamination under a third light."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from loki import HERE
from loki_fresh_data import digest, read, require, sha, write
from loki_guard_collect import EXPECTED, ready
from loki_guard_fit import LOCK as PRIOR
from loki_sampling_collect import (
    FIT,
    allowed,
    backend,
    bootstrap,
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
from loki_sampling_collect import config as source_plan

LOCK = "64234fa340de6eb995ab965f762619a1ace8d299ff4fc633c6668b0c7c366d02"
PLAN = HERE / "loki-bound-plan.json"


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed compact-neighbor plan")
    plan = read(PLAN)
    require(
        plan["baseProtocol"] == PRIOR
        and plan["modelFile"] == EXPECTED
        and plan["sourceBuildings"] == list(FIT),
        "Different experiment",
    )
    if base is not None:
        cp = base / PLAN.name
        if not cp.exists():
            cp.write_bytes(raw)
        require(sha(cp.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different local plan")
    return plan


def intended(camera, material, part):
    key = f"{LOCK}/{camera}/{material}/{part}".encode()
    return 1500 + int.from_bytes(sha256(key).digest()[:8], "big") % 1501


def compact(near, width, count):
    require(1 <= count <= len(near), "Insufficient donor")
    y, x = np.divmod(near, width)
    distance = (y - y[0]) ** 2 + (x - x[0]) ** 2
    return near[np.lexsort((near, distance))[:count]]


def make(key, rgb, mat, confidence, keys, groups, clean, plan):
    pixels = rgb.reshape(-1, 3)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).ravel()
    rows = []
    skipped = 0
    for (name, part), subject, near in neighbors(groups, rgb.shape[1], rgb.shape[0], plan):
        if len(near) < round(len(subject) * 3 / 7):
            skipped += 1
            continue
        bp = intended(key, name, part)
        count = round(len(subject) * bp / (10000 - bp))
        donor = compact(near, rgb.shape[1], count)
        i, luma = clean[name, part]
        label = keys.index(name) if name in keys else -1
        pair = [
            support(pixels, gray, mat.ravel(), confidence.ravel(), region, label, plan)
            for region in [subject, np.concatenate([subject, donor])]
        ]
        require(pair[0]["whole"] == luma, "Source support changed")
        rows.append({"index": i, "label": name, "bp": bp, "pair": pair})
    return {"instances": rows, "excluded": skipped}


def third(base, building, plan):
    require(building in FIT, "Not an authorized building")
    t = allowed(base, building, plan, ["label", "patch", "q", "p", "view"])
    chosen = {}
    missing = 0
    for key in select(building, t, plan):
        camera = t["scene"] == key
        views = np.unique(t["view"][camera])
        if len(views) < 3:
            missing += 1
            continue
        j = int(views[2])
        chosen[key] = (j, np.flatnonzero(camera & (t["view"] == j)))
    return t, chosen, missing


def sources(base, archives=None):
    """In collection mode supply input metadata. In review mode use local records only."""
    plan = source_plan(base)
    config(base)
    ready(base)
    folder = base / "bound"
    code = backend()
    for b in FIT:
        t, selected, missing = third(base, b, plan)
        require(len(selected) > 0, "No third source in building")
        index = prefixes(archives, b, selected) if archives else {}
        for n, (key, (view, ids)) in enumerate(selected.items()):
            header = {"building": b, "scene": key, "view": view, "backend": code, "protocol": LOCK}
            yield output(folder, b, key), header, t, ids, index.get(key), missing if n == 0 else 0


def collect(base, archives):
    plan = source_plan(base)
    config(base)
    ready(base)
    require(not (base / "bound" / "review.json").exists(), "Review sealed")
    if memory() < 7:
        raise SystemExit("Reserve system memory")
    model = bootstrap()
    import torch
    from inference import model_path
    from labels import MATERIAL_KEYS

    limits(torch, 6.0, 3500)
    require(digest(model_path("material")) == plan["dmsSha256"], "Changed DMS")
    i = 0
    with ZipFile(archives / "train.zip") as z:
        for i, (dest, head, t, idx, name, _) in enumerate(sources(base, z), 1):
            if dest.exists():
                require(read(dest)["header"] == head, "Changed source")
                continue
            limits(torch, gpu_floor=3000 if model.dms is None else 2680)
            rgb, groups, clean = inputs(z, head, t, idx, name)
            mat, conf = model.material(rgb)
            limits(torch)
            require(model.devices() == {"material": "CUDA"}, "Only default CUDA DMS")
            record = make(head["scene"], rgb, mat, conf, MATERIAL_KEYS, groups, clean, plan)
            require(backend() == head["backend"], "Backend changed")
            dest.parent.mkdir(parents=True, exist_ok=True)
            peak = round(torch.cuda.max_memory_reserved() / 2**20)
            write(dest, {"header": head, "peakMiB": peak, **record})
            if i % 50 == 0:
                print(i, "sources, peak", peak, "MiB", flush=True)
    print("Complete:", i, "sources", flush=True)


def read_rows(base):
    items = []
    micro = {
        "noEligibleTargetFrames": 0,
        "excludedForThirtyPercent": 0,
        "missingThirdSource": 0,
        "allocatorPeakMiB": 0,
    }
    n = 0
    for n, (dest, head, t, idx, _, miss) in enumerate(sources(base), 1):
        local = read(dest)
        require(local["header"] == head, "Different capture")
        micro["noEligibleTargetFrames"] += int(not local["instances"])
        micro["missingThirdSource"] += miss
        micro["excludedForThirtyPercent"] += local["excluded"]
        micro["allocatorPeakMiB"] = max(micro["allocatorPeakMiB"], local["peakMiB"])
        seen = set()
        for row in local["instances"]:
            k = row["index"]
            require(k in idx and k not in seen and row["label"] == t["label"][k], "Wrong target")
            seen.add(k)
            require(
                intended(head["scene"], row["label"], int(t["patch"][k])) == row["bp"], "Level mismatch"
            )
            luma = t["p"][k].tolist()
            require(row["pair"][0]["whole"] == luma, "Reference drift")
            for v, cond in zip((0.0, row["bp"] / 100), row["pair"], strict=True):
                require(cond["eligible"] or cond["whole"] == cond["selected"], "Changed fallback")
                items.append(
                    {
                        "building": head["building"],
                        "camera": n,
                        "record": k,
                        "level": v,
                        "label": row["label"],
                        "scene": t["q"][k, :6].tolist(),
                        "clean": luma,
                        **cond,
                    }
                )
    require(
        items
        and len(items) % 2 == 0
        and n + micro["missingThirdSource"] == 267
        and micro["allocatorPeakMiB"] <= 1000,
        "Incomplete panel",
    )
    data = {k: np.array([r[k] for r in items]) for k in items[0]}
    require(np.isfinite(data["signals"]).all(), "Incomplete signals")
    return data, {
        **micro,
        "sourceFrames": n,
        "cases": len(items),
        "targets": len(items) // 2,
        "active": int(data["eligible"].sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("archives", type=Path)
    a = p.parse_args()
    collect(a.base, a.archives)
