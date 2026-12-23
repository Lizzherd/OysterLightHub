"""Replay the actual panel worker on locked photographs and keep only owner histograms.

Segmenting the complete photograph here measures deployment drift. A client
would read the existing panel map without running Apollo again.
"""

import argparse
import base64
import json
import os
import subprocess
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from thor16_cache import ade_pixels, cos_pixels, reserved_rows
from thor16_data import (
    CLASSES,
    HERE,
    cv,
    np,
    old,
    plan,
    private,
    ranges,
    report_grid,
    require,
    verify,
)
from thor16_model import DOMAINS, Block


def official(device):
    """Import the actual worker under an alias to keep the B0 study helper distinct."""
    os.environ["OYSTER_APOLLO_DEVICE"] = device
    if device == "cpu":
        os.environ["OYSTER_APOLLO_LOW_MEMORY"] = "1"
    for key in (
        "OYSTER_EOUS_ADAPTER",
        "OYSTER_APOLLO_BASELINE",
        "OYSTER_PHLEGON_ADAPTER",
        "OYSTER_PYROIS_VERSION",
    ):
        os.environ.pop(key, None)
    path = HERE.parents[1] / "Apollo/segment.py"
    module_spec = spec_from_file_location("thor16_full_apollo", path)
    panel = module_from_spec(module_spec)
    module_spec.loader.exec_module(panel)
    import inference

    inference.THREADS = min(3, max(1, int(os.environ.get("OYSTER_THOR_THREADS", "2"))))
    cv.setNumThreads(1)
    return panel, inference.Models(adapters=True)


def selection(block, key, rows, cap):
    candidates = block.index[block.labels == key]
    require(len(candidates) == len(set(candidates)), "Duplicate category in a frame")

    def rank(i):
        row = rows[i]
        identity = row.get("digest", row.get("jpeg"))
        return sha256(("thor16/panel/" + key + "/" + identity).encode()).hexdigest()

    return sorted(map(int, candidates), key=rank)[:cap]


def revision():
    """Bound the measurement to the actual default worker and registered models."""
    apollo = HERE.parents[1] / "Apollo"
    return old.sha(
        {
            name: sha256((apollo / name).read_bytes()).hexdigest()
            for name in (
                "segment.py",
                "registry.py",
                "models.json",
                "labels.py",
                "regions.py",
                "inference.py",
                "eous.py",
                "apollo_compute.py",
                "aethon.py",
                "pyrois.py",
            )
        }
    )


def checked_grid(report):
    """Compare the Node projection and Python grid on the very same decoded owner."""
    counts = report_grid(report)
    data = cv.imdecode(
        np.frombuffer(base64.b64decode(report["mask"], validate=True), np.uint8), cv.IMREAD_COLOR
    )
    # Only the object IDs are needed. Do not pass pixels from the source photo.
    ids = np.zeros((*data.shape[:2], 4), np.uint8)
    ids[:, :, 0] = data[:, :, 2]
    ids[:, :, 3] = 255
    metadata = {name: report[name] for name in ("width", "height", "format", "channels")}
    metadata["nodes"] = [
        {name: r[name] for name in ("id", "parent", "kind", "label")} for r in report["nodes"]
    ]
    payload = dict(owner=metadata, rgba=base64.b64encode(ids.tobytes()).decode("ascii"))
    process = subprocess.run(
        ["node", str(HERE / "thor16_projection.js")],
        input=json.dumps(payload),
        check=True,
        encoding="utf8",
        capture_output=True,
        timeout=25,
    )
    client = json.loads(process.stdout)
    require(
        client and np.array_equal(np.stack([client[k] for k in CLASSES]), counts),
        "Client disagrees on owner channel",
    )
    return counts.tolist()


def owner(panel, engine, rgb):
    # Same PNG handoff as bridge.js, full-frame overview with no original-size tiles.
    ok, image = cv.imencode(".png", cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
    require(ok, "PNG transfer failed")
    report = panel.process(engine, image.tobytes(), local_geometry=False)
    require(
        report["width"] == rgb.shape[1] and report["height"] == rgb.shape[0], "Changed panel geometry"
    )
    devices = report["devices"]
    require(
        "ade2" in devices and "objects" in devices and "material" in devices, "Incomplete Apollo worker"
    )
    adapters = report["adapters"]
    require(
        not adapters.get("phlegonPixels", 0)
        and not adapters.get("pyroisExperiment")
        and not adapters.get("eous", {}).get("enabled"),
        "Override on worker",
    )
    return dict(
        grid=checked_grid(report),
        ownerParity=True,
        aethon=adapters.get("aethonVersion") or "off",
        devices=devices,
        seconds=report["seconds"],
        nodes=len(report["nodes"]),
    )


def replay(root, device, *, check=False, limit=None):
    folder = private(root)
    index = verify(root, audit=not check)
    if check:
        lock = dict(selected=CLASSES, stage="smoke")
        split = "train"
        cap = 1
    else:
        lock = old.load(folder / "lock.json")
        split = "audit"
        cap = plan()["gates"]["panelPerClass"]
    evidence = folder / ("worker-test-parity" if check else "worker-audit")
    evidence.mkdir(exist_ok=True)
    panel = engine = None
    commit = revision()
    summary = {}
    groups = {}
    processed = 0
    for domain in DOMAINS:
        rows = (
            reserved_rows(root, folder) if domain == "portrait" and not check else index[domain][split]
        )
        block = Block(root, domain, split)
        picks = {k: selection(block, k, rows, cap) for k in lock["selected"]}
        frames = sorted(set().union(*(set(ids) for ids in picks.values())))
        if domain == "ade":
            source = ranges(root / "eous-v1", None)
        counts = {}
        instances = Counter()
        adapters = Counter()
        times = []
        devices = {}
        for i in frames:
            row = rows[i]
            digest = row.get("digest", row.get("jpeg"))
            path = evidence / (digest + ".json")
            if path.exists():
                detail = old.load(path)
                require(
                    detail["lock"] == old.sha(lock)
                    and detail["image"] == digest
                    and detail["worker"] == commit,
                    "Changed replay",
                )
            else:
                if limit is not None and processed >= limit:
                    print("Paused after", processed, "panel passes", flush=True)
                    return
                if engine is None:
                    panel, engine = official(device)
                rgb = cos_pixels(root, row) if domain == "portrait" else ade_pixels(source, row)
                detail = owner(panel, engine, rgb)
                detail.update(lock=old.sha(lock), image=digest, worker=commit)
                old.write(path, detail, compact=True)
                processed += 1
                print("Real panel", domain, processed, "seconds", detail["seconds"], flush=True)
            require(detail["ownerParity"] is True, "Missing owner parity")
            adapters[detail["aethon"]] += 1
            counts[i] = detail["grid"]
            for k, v in detail["devices"].items():
                instances[k] += 1
                devices.setdefault(k, set()).add(v)
            times.append(detail["seconds"])
        groups[domain] = {
            k: dict(indices=ids, counts=[counts[i][CLASSES.index(k)] for i in ids])
            for k, ids in picks.items()
        }
        summary[domain] = dict(
            worker=commit,
            checkedOwnerFrames=len(frames),
            aethon=adapters,
            images=len(frames),
            classes={k: len(v) for k, v in picks.items()},
            repeatedRows=sum(map(len, picks.values())) - len(frames),
            instances=instances,
            providers={k: sorted(v) for k, v in devices.items()},
            seconds=np.percentile(times, [50, 90]).round(3).tolist(),
        )
    final = dict(lock=old.sha(lock), summary=summary, groups=groups)
    old.write(folder / ("smoke.json" if check else "owner.json"), final)
    print("Panel", summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    replay(args.root, args.device, check=args.smoke, limit=args.limit)
