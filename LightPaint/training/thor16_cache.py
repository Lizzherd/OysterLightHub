"""Local-only preparation for the independent low-resolution Apollo branch.

Disjoint Eous training and development frames reuse B2's unadapted outputs.
The old Eous audit group is excluded entirely. COS targets were measured
using B0 and independent public ADE labels supply a second evaluation domain.
"""

import argparse
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image
from thor14_data import context, grid, pixels, public_targets, tokens, values
from thor15_data import RESERVED
from thor16_data import (
    CLASSES,
    PLAN,
    PROSPECTIVE,
    approximation,
    cv,
    digest,
    np,
    old,
    plan,
    private,
    ranges,
    require,
    verify,
)

# isort: split
import background
from eous_data import Index
from eous_views import model
from segment import mask_file
from thor14_data import B0_SHA256
from thor14_index import SOURCES, portrait_source


def future(root, parts):
    """Seal the eligible account and image order without opening any luminance labels."""
    folder = private(root)
    verify(root)
    target = folder / "future.json"
    require(not target.exists() and not (folder / "lock.json").exists(), "Future study already fixed")
    location = root / "thor15/prospective"
    require(digest(location / "search.ndjson") == PROSPECTIVE, "Wrong public sample pool")
    group = {r["id"]: r for r in old.records(location / "search.ndjson")}
    reference = set()
    works = set()
    authors = set()
    links = {}
    prior = Index()

    def add(record):
        require(record["id"] not in reference, "Duplicate frame")
        sig = record["bytesHash"], "", int(record["hash"], 16), int(record["mirror"], 16)
        require(not prior.contains(sig), "Duplicate or mirror")
        prior.add(sig)
        reference.add(record["id"])
        authors.add(record["author"])
        works.add(record["work"])

    for source in SOURCES:
        for record in old.records(portrait_source(root, source)):
            add(record)
    for name, value in RESERVED.items():
        require(digest(root / "sif-next/check-776" / name) == value, "Changed old audit")
    for record in old.records(root / "sif-next/check-776/global-obs.ndjson"):
        add(record)
    require(len(reference) == 10436, "Unexpected previous image count")
    for item in group.values():
        author = item["author"]
        require(
            author not in authors
            and item["work"] not in works
            and links.setdefault(author, item["split"]) == item["split"],
            "Publishing account overlap",
        )
    for d in sorted(location.glob("odin-*/identity.ndjson")):
        for record in old.records(d):
            add(record)
    ledger = old.load(location / "masks-summary.json")
    frames = []
    for section in parts:
        require(section in {"future-a", "future-b", "future-c", "future-d"}, "Invalid prospective group")
        path = location / section
        report = old.load(path / "status.json")
        require(
            report["group"] == "future" and report["sha"] == digest(path / "global.ndjson"),
            "Wrong private manifest",
        )
        actual = {r["id"]: r for r in old.records(path / "identity.ndjson")}
        for item in old.records(path / "global.ndjson"):
            row = actual[item["id"]]
            require(
                item["singleFrameChecked"]
                and group[row["id"]]["split"] == "future"
                and all(
                    item[k] == group[row["id"]][k] == row[k]
                    for k in ("file", "author", "work", "source")
                ),
                "Wrong group",
            )
            detail = ledger[row["id"]]
            require(
                detail["person"]
                and detail["labels"]
                and set(detail["labels"]) <= set(CLASSES)
                and detail["source"] == row["bytesHash"],
                "Missing target class",
            )
            add(row)
            masks = mask_file(location / "presence", item)
            frames.append(
                dict(
                    image=item,
                    digest=row["bytesHash"],
                    labels=detail["labels"],
                    maskDigest=digest(masks),
                )
            )
    counts = {
        label: dict(
            images=sum(label in r["labels"] for r in frames),
            groups=len({r["image"]["author"] for r in frames if label in r["labels"]}),
        )
        for label in CLASSES
    }
    summary = dict(
        groups=len({r["image"]["author"] for r in frames}),
        works=len({r["image"]["work"] for r in frames}),
        photos=len(frames),
        classes=counts,
        b0=B0_SHA256,
    )
    frozen = dict(plan=PLAN, frames=frames, parts=parts, summary=summary)
    old.write(target, frozen, compact=True)
    print("Independent COS", summary, old.sha(frozen), flush=True)


def cos_pixels(root, row):
    file = (root / row["image"]["file"]).resolve()
    require(
        file.is_relative_to(root.resolve()) and digest(file) == row["digest"], "Portrait bytes changed"
    )
    rgb = pixels(root, row["image"])
    if "scene" in row:
        require(context(rgb) == row["scene"], "Training scene mismatch")
    return rgb


def reserved_rows(root, folder):
    data = old.load(folder / "future.json")
    lock = old.load(folder / "lock.json")
    require(data["plan"] == PLAN and old.sha(data) == lock["future"], "New image membership changed")
    return data["frames"]


def portrait_targets(root, row):
    if "truth" in row:
        return row["truth"]
    folder = root / "thor15/prospective/presence"
    path = mask_file(folder, row["image"])
    require(digest(path) == row["maskDigest"], "B0 audit mask changed")
    target = background.measure(folder, row["image"], root)["background"]
    return {k: target[k] for k in row["labels"]}


def ade_pixels(source, row):
    raw = source("ADEChallengeData2016/images/validation/" + row["key"] + ".jpg")
    require(sha256(raw).hexdigest() == row["jpeg"], "Public RGB changed")
    return cv.cvtColor(cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)


def ade_targets(source, row, rgb):
    raw = source("ADEChallengeData2016/annotations/validation/" + row["key"] + ".png")
    if "mask" in row:
        require(sha256(raw).hexdigest() == row["mask"], "Public label mismatch")
    with Image.open(BytesIO(raw)) as label:
        truth = np.asarray(label)
    if (truth > 0).mean() < 0.25:
        return {}
    pair = public_targets(rgb, truth)
    if pair is None:
        return {}
    return {k: v for k, v in pair[0].items() if k in CLASSES}


def prepare_public(root):
    """Reuse frozen B2 scene predictions, ignoring the Eous alternate and its gate."""
    folder = private(root)
    study = root / "eous-v1"
    data = verify(root)
    require(not (folder / "lock.json").exists(), "Already sealed")
    for name in ("train", "development"):
        cache = old.load(study / (name + "-cache.json"))
        pred = []
        for row in data["ade"][name]:
            path = study / "views" / (row["key"] + ".npz")
            require(digest(path) == cache["hashes"][row["key"]], "B2 cache changed")
            with np.load(path, allow_pickle=False) as src:
                require(str(src["jpeg"]) == row["jpeg"], "Bad cached frame")
                pred.append(approximation(src["a"], src["p"]))
        store_counts(folder, "ade", name, data["ade"][name], pred, "eous-" + cache["device"])


def store_counts(folder, domain, part, rows, maps, provider):
    require(len(rows) == len(maps), "Wrong support size")
    path = folder / f"{domain}-{part}-support.npy"
    stack = np.stack(maps).astype(np.uint8)
    require(stack.shape == (len(rows), 2, 64) and np.all(stack.sum(1) <= 36), "Wrong cell content")
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.save(stream, stack)
    temp.replace(path)
    meta = dict(
        protocol=PLAN, members=old.sha(rows), count=len(stack), digest=digest(path), provider=provider
    )
    old.write(path.with_suffix(".json"), meta)
    print("Apollo support", domain, part, meta, flush=True)


def support(folder, domain, part, rows):
    path = folder / f"{domain}-{part}-support.npy"
    meta = old.load(path.with_suffix(".json"))
    require(
        meta["protocol"] == PLAN and meta["members"] == old.sha(rows) and meta["digest"] == digest(path),
        "Changed support map",
    )
    result = np.load(path, allow_pickle=False)
    require(result.shape == (len(rows), 2, 64) and np.all(result.sum(1) <= 36), "Incorrect scene shape")
    return result, meta


def scene_session(device):
    if device == "cpu":
        engine = model(device)
        import inference

        inference.THREADS = min(3, max(1, int(os.environ.get("OYSTER_THOR_THREADS", "2"))))
        return engine
    os.environ["OYSTER_APOLLO_DEVICE"] = "cuda"
    import inference
    from registry import model_path

    inference.THREADS = 1
    require(inference.compute.ACTIVE == "cuda" and inference.compute.cuda_room(1500), "CUDA unavailable")
    # Cap the single ORT arena at 1 GiB, leaving room for the driver and shared libraries.
    options = inference.ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    provider = (
        "CUDAExecutionProvider",
        {
            "gpu_mem_limit": str(1 << 30),
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "use_tf32": "0",
            "cudnn_conv_use_max_workspace": "0",
        },
    )
    graph = inference.ort.InferenceSession(str(model_path("ade2")), options, providers=[provider])
    graph.disable_fallback()
    require(inference.compute.name(graph) == "CUDA", "CUDA not active")
    active = graph.get_provider_options()[provider[0]]
    require(int(active["gpu_mem_limit"]) == 1 << 30, "Unexpected CUDA allocator limit")
    engine = inference.Models(adapters=False)
    engine.nets["ade2"] = graph
    print("B2 active", graph.get_providers()[0], "ORT arena bytes", active["gpu_mem_limit"], flush=True)
    return engine


def scene(root, device, *, audit=False, limit=None):
    """Stand-alone research precomputation. Live clients can use existing owner maps."""
    os.environ["OYSTER_EOUS_ADAPTER"] = "0"
    os.environ["OYSTER_APOLLO_BASELINE"] = "1"
    data = verify(root, audit=audit)
    folder = private(root)
    if not audit:
        require(not (folder / "lock.json").exists(), "Already sealed")
    engine = None
    count = 0
    parts = (
        [("portrait", "audit"), ("ade", "audit")]
        if audit
        else [("portrait", "train"), ("portrait", "development")]
    )
    for domain, part in parts:
        if domain == "ade":
            source = ranges(root / "eous-v1", None)
            rows = data[domain][part]
        else:
            rows = reserved_rows(root, folder) if audit else data[domain][part]
        path = folder / (domain + "-" + part + "-partial")
        path.mkdir(exist_ok=True)
        results = []
        used = set()
        for i, row in enumerate(rows, 1):
            signature = row["digest" if domain == "portrait" else "jpeg"]
            temp = path / (signature + ".json")
            if temp.exists():
                entry = old.load(temp)
                require(entry["protocol"] == PLAN and entry["digest"] == signature, "Stale support")
                results.append(np.asarray(entry["counts"], np.uint8))
                used.add(entry["provider"])
                continue
            if limit is not None and count >= limit:
                print("Partial batch complete", count, flush=True)
                return
            if engine is None:
                engine = scene_session(device)
            rgb = cos_pixels(root, row) if domain == "portrait" else ade_pixels(source, row)
            ids, conf = engine.scene(rgb, eous_full_frame=False)
            require(engine.devices() == {"ade2": device.upper()}, "B2 provider changed")
            patch = approximation(ids, conf)
            results.append(patch)
            used.add(device)
            old.write(
                temp,
                dict(protocol=PLAN, digest=signature, counts=patch.tolist(), provider=device),
                compact=True,
            )
            count += 1
            if count == 1 or count % 50 == 0:
                print("B2", device, domain, part, i, len(rows), flush=True)
        store_counts(folder, domain, part, rows, results, sorted(used))


def portrait_assignments(rows):
    """A shared image can be in the first 320 for one class, yet outside for the other."""
    cap = plan()["training"]["maxRowsPerClass"]
    by_label = {}
    for key in CLASSES:
        rank = sorted(
            (r["digest"] for r in rows if key in r["labels"]),
            key=lambda value: sha256(("thor16/" + key + "/" + value).encode()).hexdigest(),
        )
        by_label[key] = set(rank[:cap])
    require(
        set.union(*by_label.values()) == {row["digest"] for row in rows}, "Training membership mismatch"
    )
    return by_label


def materialize(root, *, audit=False, domain_only=None):
    """Create features only from source RGB and B2 presence. Keep B0 labels separate."""
    folder = private(root)
    data = verify(root, audit=audit)
    if not audit:
        require(not (folder / "lock.json").exists(), "Already sealed")
    require(
        domain_only is None or (not audit and domain_only in ("portrait", "ade")),
        "Only train and development may be prepared separately",
    )
    for domain in ("portrait", "ade"):
        if domain_only is not None and domain_only != domain:
            continue
        if domain == "ade":
            source = ranges(root / "eous-v1", None)
        for part in ["audit"] if audit else ["train", "development"]:
            rows = reserved_rows(root, folder) if domain == "portrait" and audit else data[domain][part]
            maps, meta = support(folder, domain, part, rows)
            assignment = portrait_assignments(rows) if domain == "portrait" and part == "train" else None
            descriptors = []
            targets = []
            keys = []
            groups = []
            labels = []
            scenes = []
            masks = []
            indices = []
            for i, row in enumerate(rows):
                if domain == "portrait":
                    rgb = cos_pixels(root, row)
                    truth = portrait_targets(root, row)
                    if assignment is not None:
                        truth = {k: v for k, v in truth.items() if row["digest"] in assignment[k]}
                    group = row["image"]["author"]
                else:
                    rgb = ade_pixels(source, row)
                    truth = ade_targets(source, row, rgb)
                    group = row["key"]
                if not truth:
                    continue
                sample = grid(rgb)
                for label, y in sorted(truth.items()):
                    keys.append(len(descriptors))
                    groups.append(group)
                    labels.append(label)
                    targets.append(y)
                    masks.append(maps[i, CLASSES.index(label)])
                descriptors.append(tokens(sample))
                indices.append(i)
                scenes.append([*context(rgb), *values(sample)])
            dest = folder / f"{domain}-{part}.npz"
            tmp = dest.with_suffix(".pending")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    tokens=np.asarray(descriptors),
                    target=np.asarray(targets),
                    key=np.asarray(keys),
                    group=np.asarray(groups),
                    label=np.asarray(labels),
                    scene=np.asarray(scenes),
                    votes=np.asarray(masks),
                    index=np.asarray(indices),
                )
            tmp.replace(dest)
            stats = dict(
                images=len(indices),
                groups=len(set(groups)),
                regions=len(labels),
                support=meta,
                digest=digest(dest),
            )
            old.write(dest.with_suffix(".json"), stats)
            print("Training features", domain, part, stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["future", "public", "scene", "measure"])
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--limit", type=int)
    cli.add_argument("--groups", nargs="+")
    cli.add_argument(
        "--domain", choices=["portrait", "ade"], help="Optional training-only measurement partition"
    )
    a = cli.parse_args()
    cv.setNumThreads(1)
    if a.domain and (a.action != "measure" or a.audit):
        cli.error("--domain requires measure without --audit")
    if a.action == "future":
        future(a.root, a.groups)
    elif a.action == "public":
        prepare_public(a.root)
    elif a.action == "scene":
        scene(a.root, a.device, audit=a.audit, limit=a.limit)
    else:
        materialize(a.root, audit=a.audit, domain_only=a.domain)
