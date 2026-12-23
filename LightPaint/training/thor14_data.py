"""Prepare cache-only data for Thor 1.4, with the sealed audit kept separate."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np
from background import KERNEL, LOOKUP, OBJECTS, PERSON_GUARD
from PIL import Image
from segment import B0_SHA256, mask_file, pixels
from thor14_index import (
    SOURCES,
    archive,
    digest,
    old,
    plan,
    portrait_partition,
    portrait_source,
    require,
)
from thor_grid import context, grid, values

CLASSES = sorted(old.load(old.ASSETS / "thor.json")["classes"])
TAGS = list(OBJECTS)
MANIFEST = "e6214cc6dac7de646bdf6323bf449e40d45461e2106cb10a3f48ebac16538d24"
TOKENS = [
    "row",
    "column",
    "distance",
    "y",
    "yRange",
    "bright",
    "dark",
    "yDev",
    "redBlue",
    "green",
    "saturation",
    "rbDev",
    "gradient",
    "horizontal",
    "vertical",
    "redLight",
    "greenLight",
    "texture",
]
PARTITION = "f5eff1eb8de2369f07022e35d77742b1386f1c9a42d7e6763ecf313c6adbc054"


def access(job, audit=False):
    plan()
    info = old.load(job / "index.json")
    require(
        info["manifest"] == MANIFEST and old.sha(info) == PARTITION,
        "Unexpected public or portrait partition",
    )
    if audit:
        require((job / "decision.json").is_file(), "Training and selection must finish before audit")
        decision = old.load(job / "decision.json")
        report = old.load(job / "result.json")
        require(
            decision["stage"] == "sealed"
            and decision["pass"]
            and not report["audited"]
            and decision == report["decision"]
            and report["development"][decision["name"]]["passed"]
            and decision["index"] == old.sha(info)
            and decision["digest"] == old.sha(old.load(job / "selected.json")),
            "Not eligible for audit",
        )
    return info


def tiles(x):
    return x.reshape(8, 6, 8, 6).transpose(0, 2, 1, 3).reshape(8, 8, 36)


def tokens(sample):
    """Class-agnostic 48x48 grid used by both deployment and the experiment.

    All cells are seen before the model receives a queried class. No mask,
    region position, target statistic, image identity or exposure source.
    """
    r, g, b = sample.astype(np.float64).transpose(2, 0, 1)
    y = np.floor(0.2126 * r + 0.7152 * g + 0.0722 * b + 0.5)
    rb = r - b
    gy = 2 * g - r - b
    c = sample.max(2).astype(np.float64) - sample.min(2)
    texture = np.zeros_like(y)
    texture[:, 1:] += np.minimum(np.abs(np.diff(y, axis=1)), 80)
    texture[1:] += np.minimum(np.abs(np.diff(y, axis=0)), 80)
    u, v = np.indices((8, 8))
    z = tiles(y)
    red = tiles(rb)
    green = tiles(gy)
    z2 = z.reshape(8, 8, 6, 6)
    center = z.mean(2)
    contrast = np.sqrt(np.maximum(0, (z * z).mean(2) - center**2))
    horiz = np.abs(z2[:, :, :, 3:].sum((2, 3)) - z2[:, :, :, :3].sum((2, 3))) / 18
    vert = (z2[:, :, :3, :].sum((2, 3)) - z2[:, :, 3:, :].sum((2, 3))) / 18
    features = [
        (u - 3.5) / 3.5,
        (v - 3.5) / 3.5,
        np.hypot(u - 3.5, v - 3.5) / 5,
        (center - y.mean()) / 64,
        np.ptp(z, axis=2) / 128,
        (z >= 205).mean(2),
        (z <= 48).mean(2),
        contrast / 40,
        (red.mean(2) - rb.mean()) / 32,
        (green.mean(2) - gy.mean()) / 32,
        tiles(c).mean(2) / 64,
        np.sqrt(np.maximum(0, (red * red).mean(2) - red.mean(2) ** 2)) / 20,
        (z.max(2) + z.min(2) - center * 2) / 64,
        horiz / 32,
        vert / 32,
        ((z * red).sum(2) - center * red.sum(2)) / (36 * np.maximum(10, contrast) * 20),
        ((z * green).sum(2) - center * green.sum(2)) / (36 * np.maximum(10, contrast) * 20),
        tiles(texture).mean(2) / 32,
    ]
    x = np.stack(features, axis=-1).reshape(64, -1)
    require(x.shape == (64, len(TOKENS)) and np.isfinite(x).all(), "Unexpected grid values")
    return (np.floor(x * 1e5 + 0.5) / 1e5).clip(-4, 4).astype(np.float32)


def segment_labels(mask):
    require(mask.shape == (256, 128) and mask.dtype == np.uint8, "Bad B0 mask")
    label, conf = mask[:128], mask[128:]
    human = label == 12
    guard = cv.dilate(human.astype(np.uint8), PERSON_GUARD) != 0
    kinds = LOOKUP[label]
    good = (cv.erode(kinds, KERNEL) == cv.dilate(kinds, KERNEL)) & (conf >= 153) & ~guard
    return kinds, good


def regions(kinds, stable):
    present = np.where(np.bincount(kinds[stable], minlength=len(OBJECTS) + 1)[1:] >= 164)[0]
    return {TAGS[i]: stable & (kinds == i + 1) for i in present}


def public_targets(rgb, truth):
    require(
        truth.shape == rgb.shape[:2] and truth.max() <= 150 and truth.ndim == 2, "Incorrect ADE pixels"
    )
    label = cv.resize(truth, (128, 128), interpolation=cv.INTER_NEAREST_EXACT)
    if (label == 13).mean() > 0.005:
        return None
    # ADE index 0 is unlabeled. Keep it out of all pooled targets.
    mapped = (label.astype(np.int16) - 1).astype(np.uint8)
    merged = np.vstack([mapped, np.full_like(mapped, 255)])
    kinds, stable = segment_labels(merged)
    obj = regions(kinds, stable)
    picture = cv.resize(rgb, (128, 128), interpolation=cv.INTER_AREA).astype(np.float32)
    y = picture @ [0.2126, 0.7152, 0.0722]
    rb = picture[:, :, 0] - picture[:, :, 2]
    values = {}
    for name, m in obj.items():
        a, b, c = np.percentile(y[m], [5, 50, 95])
        values[name] = np.round(
            [b - np.median(y), c - b, b - a, np.median(rb[m]) - np.median(rb)], 2
        ).tolist()
    return values, obj


class Store:
    def __init__(self, name, part):
        self.name, self.part = name, part
        self.t = []
        self.x = []
        self.counts = Counter()
        self.y = []
        self.group = []
        self.aux = []
        self.key = []
        self.label = []
        self.examples = []

    def append(self, rgb, truth, masks, group, scene=None):
        self.counts["photos"] += 1
        require(set(masks) == set(truth), "Measurement support mismatch")
        if not masks:
            self.counts["unusable"] += 1
            return
        if scene is None:
            scene = context(rgb)
        sample = grid(rgb)
        self.t.append(tokens(sample))
        self.x.append([*scene, *values(sample)])
        if len(self.examples) < 6:
            self.examples.append(sample)
        for name in sorted(masks):
            self.key.append(len(self.t) - 1)
            self.label.append(name)
            self.group.append(group)
            self.y.append(truth[name])
            m = masks[name].reshape(8, 16, 8, 16).sum((1, 3)).ravel()
            self.aux.append(m / m.sum())
            self.counts["regions"] += 1
            self.counts["supported"] += int(name in CLASSES)

    def save(self, job):
        dest = job / (self.name + "-" + self.part + ".npz")
        tmp = dest.with_suffix(".partial")
        with tmp.open("wb") as fp:
            np.savez(
                fp,
                tokens=np.stack(self.t),
                scene=np.asarray(self.x),
                target=np.asarray(self.y),
                key=np.array(self.key),
                group=np.array(self.group),
                label=np.array(self.label),
                aux=np.asarray(self.aux, np.float32),
                examples=np.stack(self.examples),
            )
        tmp.replace(dest)
        stats = dict(
            **self.counts, usedImages=len(self.t), groups=len(set(self.group)), digest=digest(dest)
        )
        old.write(dest.with_suffix(".json"), stats)
        print(self.name, self.part, stats, flush=True)
        return stats


def public(job, parts):
    info = access(job, "audit" in parts)
    rows = list(old.records(job / "public.ndjson"))
    require(old.sha(rows) == info["manifest"], "Public list changed")
    _, read = archive(job)
    for part in parts:
        db = Store("ade", part)
        for i, row in enumerate((s for s in rows if s["split"] == part), 1):
            name = row["key"]
            data = read("images/training/" + name + ".jpg")
            require(sha256(data).hexdigest() == row["imageDigest"], "Changed public photograph")
            rgb = cv.cvtColor(
                cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB
            )
            with Image.open(BytesIO(read("annotations/training/" + name + ".png"))) as mask:
                truth = np.asarray(mask)
            item = public_targets(rgb, truth)
            if item is None:
                db.counts["personExcluded"] += 1
            else:
                db.append(rgb, *item, row["category"])
            if i % 800 == 0:
                print("ADE", part, i, flush=True)
        db.save(job)


def portraits(root, job, parts):
    info = access(job, "audit" in parts)
    for part in parts:
        db = Store("portrait", part)
        keys = []
        for source in [SOURCES[-1]] if part == "audit" else [old.MAIN, old.ART, "odin13-train"]:
            folder = root / ("odin-next/new-masks" if source.startswith("odin") else "mask-b0-r1")
            if part == "audit":
                folder = job / "audit-masks"
            targets = (
                job / "cos-audit.ndjson" if part == "audit" else root / (source + "-surfaces.ndjson")
            )
            a = old.records(root / (source + ".ndjson"))
            b = old.records(portrait_source(root, source))
            c = old.records(targets)
            for row, obs, s in zip(a, b, c, strict=True):
                if part != portrait_partition(source, row["author"]):
                    continue
                require(
                    all(row[k] == obs[k] == s[k] for k in ("id", "author", "source")),
                    "Portrait observations out of order",
                )
                keys.append([obs["id"], obs["author"], obs["bytesHash"]])
                if not s["background"]:
                    db.counts["photos"] += 1
                    db.counts["unusable"] += 1
                    continue
                rgb = pixels(root, row)
                require(context(rgb) == obs["scene"], "Scene changed")
                mask = cv.imdecode(np.fromfile(mask_file(folder, row), np.uint8), cv.IMREAD_GRAYSCALE)
                masks = regions(*segment_labels(mask))
                db.append(rgb, s["background"], masks, obs["author"], obs["scene"])
                if len(keys) % 1000 == 0:
                    print("Portrait", part, len(keys), flush=True)
        require(info["checked"]["partitions"][part] == old.sha(keys), "Changed portrait assignments")
        db.save(job)


def cos_audit(root, job):
    """Infer only the new COS audit masks, with one CUDA session and no fallback."""
    access(job, True)
    import apollo_compute as backend
    import background
    import onnxruntime as ort
    from thor_audit import segmentation
    from thor_open import write_rows

    require(backend.ACTIVE == "cuda" and backend.cuda_room(3072), "Need allocated CUDA slot")
    checkpoint = root / "segformer-b0" / "model.onnx"
    require(digest(checkpoint) == B0_SHA256, "Unexpected segmentation model")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.log_severity_level = 3
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    provider = {
        "gpu_mem_limit": 268435456,
        "arena_extend_strategy": "kSameAsRequested",
        "use_tf32": "0",
        "cudnn_conv_algo_search": "HEURISTIC",
        "cudnn_conv_use_max_workspace": "0",
    }
    engine = ort.InferenceSession(str(checkpoint), opt, providers=[("CUDAExecutionProvider", provider)])
    require(backend.name(engine) == "CUDA", "CUDA fallback")
    engine.disable_fallback()
    folder = job / "audit-masks"
    folder.mkdir(exist_ok=True)
    rows = list(old.records(root / (SOURCES[-1] + ".ndjson")))
    obs = list(old.records(portrait_source(root, SOURCES[-1])))
    results = []
    for i, (row, ref) in enumerate(zip(rows, obs, strict=True), 1):
        full = (root / row["file"]).resolve()
        require(
            full.is_relative_to(root.resolve())
            and row["id"] == ref["id"]
            and digest(full) == ref["bytesHash"],
            "Changed audit photo",
        )
        file = mask_file(folder, row)
        if not file.is_file():
            tmp = file.with_suffix(".partial")
            tmp.write_bytes(segmentation(engine, pixels(root, row)))
            tmp.replace(file)
        results.append(background.measure(folder, row, root))
        if i % 50 == 0:
            print("CUDA B0", i, len(rows), flush=True)
    require(backend.name(engine) == "CUDA", "CUDA changed")
    write_rows(job / "cos-audit.ndjson", results)
    old.write(
        job / "cos-provider.json",
        dict(
            first=engine.get_providers()[0],
            ort=ort.__version__,
            checkpoint=B0_SHA256,
            images=len(results),
            arenaLimitMiB=256,
        ),
    )
    print("B0 provider", engine.get_providers(), ort.__version__, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["prepare", "audit", "cos"])
    args = cli.parse_args()
    root = args.root
    job = root / "thor14"
    cv.setNumThreads(1)
    if args.action == "prepare":
        require(
            not (job / "decision.json").exists() and not (job / "fitting.json").exists(),
            "Study already fitted",
        )
    if args.action == "cos":
        cos_audit(root, job)
    else:
        parts = ["audit"] if args.action == "audit" else ["train", "development"]
        public(job, parts)
        portraits(root, job, parts)
