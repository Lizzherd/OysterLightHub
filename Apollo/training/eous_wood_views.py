"""Frozen full-frame Eous views of separate RELLIS-3D sequences."""

import argparse
import os
from pathlib import Path

from eous_hd_views import checksum
from eous_views import model, predict
from eous_wood_data import (
    PLAN,
    authorized,
    np,
    pixels,
    read,
    require,
    resized,
    source,
    stamp,
    write,
)

# isort: split
from eous import valid_pair


def file(job, row, side):
    return job / "wood/views" / (row["key"] + "_" + str(side) + ".npz")


def cache(job, row, side):
    path = file(job, row, side)
    meta = read(path.with_suffix(".json"))
    require(
        meta["protocol"] == PLAN
        and meta["image"] == row["image"]
        and meta["size"] == side
        and meta["cache"] == checksum(path),
        "Unverified prediction",
    )
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in ("a", "p", "b", "q", "f", "l")}


def collect(job, device, *, audit=False):
    manifest = authorized(job, audit=audit)
    if not audit:
        require(not (job / "wood/lock.json").exists(), "Sealed experiment")
    (job / "wood/views").mkdir(exist_ok=True)
    os.environ["OYSTER_EOUS_ADAPTER"] = "0"
    os.environ["OYSTER_APOLLO_BASELINE"] = "1"
    provider = device.upper()
    engine = None
    with source(job) as src:
        for part in ["audit"] if audit else ["train", "development"]:
            ledger = []
            rows = manifest["rows"][part]
            for i, row in enumerate(rows, 1):
                original = pixels(src, row)
                for side in [1920] if part == "train" else [1920, 1800]:
                    path = file(job, row, side)
                    meta = path.with_suffix(".json")
                    if meta.exists():
                        item = read(meta)
                        require(
                            item["image"] == row["image"]
                            and item["size"] == side
                            and item["protocol"] == PLAN
                            and item["cache"] == checksum(path),
                            "Wrong woodland views",
                        )
                        ledger.append(item)
                        continue
                    if engine is None:
                        engine = model(device)
                        if device == "cuda":
                            import apollo_compute

                            require(apollo_compute.cuda_room(1500), "No GPU slot")
                            engine.onnx("ade2").disable_fallback()
                    rgb = resized(original, side)
                    result = predict(engine, rgb)
                    require(engine.devices() == {"ade2": provider}, "Unexpected provider switch")
                    for a, p in (("a", "p"), ("b", "q")):
                        require(
                            valid_pair((result[a], result[p]), rgb.shape[:2]), "Incorrect view shape"
                        )
                    tmp = path.with_suffix(".pending")
                    with tmp.open("wb") as fp:
                        np.savez(fp, **result)
                    tmp.replace(path)
                    item = dict(
                        protocol=PLAN,
                        cache=checksum(path),
                        image=row["image"],
                        size=side,
                        provider=provider,
                    )
                    write(meta, item)
                    ledger.append(item)
                    del result
                if i == 1 or i % 10 == 0:
                    print("Woodland", part, provider, i, len(rows), flush=True)
            details = dict(
                protocol=PLAN,
                entries=len(ledger),
                images=len(rows),
                digest=stamp(ledger),
                providers=sorted({r["provider"] for r in ledger}),
            )
            write(job / "wood" / f"views-{part}.json", details)
            print("Woodland", part, details, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["prepare", "audit"])
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = cli.parse_args()
    collect(args.root / "eous-hd", args.device, audit=args.action == "audit")
