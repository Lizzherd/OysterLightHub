"""Run one frozen scene session. No label file is read during feature prediction."""

import argparse
import os
from pathlib import Path

from eous_hd_data import (
    PLAN_SHA,
    np,
    pixels,
    read,
    require,
    resize,
    stamp,
    verify,
    write,
)
from eous_views import model, predict

# isort: split
from eous import valid_pair


def checksum(path):
    with path.open("rb") as stream:
        import hashlib

        return hashlib.file_digest(stream, "sha256").hexdigest()


def data_file(job, key, size):
    return job / "views" / f"{key}_{size}.npz"


def cache(job, row, size):
    path = data_file(job, row["key"], size)
    meta = read(path.with_suffix(".json"))
    require(
        meta["source"] == row["image"]
        and meta["size"] == size
        and meta["protocol"] == PLAN_SHA
        and meta["cache"] == checksum(path),
        "Unverified prediction",
    )
    with np.load(path, allow_pickle=False) as src:
        z = {k: src[k] for k in ["a", "b", "p", "q", "f", "l"]}
    return z


def collect(job, device, *, audit=False):
    entries = verify(job, audit=audit)["rows"]
    if not audit:
        require(not (job / "lock.json").exists(), "Already selected")
    (job / "views").mkdir(exist_ok=True)
    os.environ["OYSTER_EOUS_ADAPTER"] = "0"
    os.environ["OYSTER_APOLLO_BASELINE"] = "1"
    provider = device.upper()
    net = None
    for part in ["audit"] if audit else ["train", "development"]:
        inventory = []
        for i, row in enumerate(entries[part], 1):
            original = pixels(job, row)
            for side in [1920] if part == "train" else [1920, 1800]:
                dest = data_file(job, row["key"], side)
                manifest = dest.with_suffix(".json")
                if manifest.exists():
                    meta = read(manifest)
                    require(
                        meta["source"] == row["image"]
                        and meta["size"] == side
                        and meta["protocol"] == PLAN_SHA
                        and meta["cache"] == checksum(dest),
                        "Cache mismatch",
                    )
                    inventory.append(meta)
                    continue
                if net is None:
                    net = model(device)
                    if provider == "CUDA":
                        import apollo_compute

                        require(apollo_compute.cuda_room(1500), "GPU is reserved")
                        net.onnx("ade2").disable_fallback()
                rgb = resize(original, side)
                result = predict(net, rgb)
                require(net.devices() == {"ade2": provider}, "Provider changed")
                for label, confidence in [("a", "p"), ("b", "q")]:
                    require(valid_pair((result[label], result[confidence]), rgb.shape[:2]), "Bad output")
                require(
                    all(
                        result[k].shape == (192, 192) and result[k].dtype == np.uint8 for k in ("f", "l")
                    ),
                    "Bad support map",
                )
                tmp = dest.with_suffix(".partial")
                with tmp.open("wb") as f:
                    np.savez(f, **result)
                tmp.replace(dest)
                meta = dict(
                    protocol=PLAN_SHA,
                    cache=checksum(dest),
                    source=row["image"],
                    size=side,
                    provider=provider,
                )
                write(manifest, meta)
                inventory.append(meta)
                del result
            if i % 10 == 0 or i == 1:
                print("B2", part, provider, i, "/", len(entries[part]), flush=True)
        summary = dict(
            protocol=PLAN_SHA,
            images=len(entries[part]),
            processed=len(inventory),
            providers=sorted({r["provider"] for r in inventory}),
            digest=stamp(inventory),
        )
        write(job / f"views-{part}.json", summary)
        print("B2 completed", part, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("part", choices=["prepare", "audit"])
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    collect(args.root / "eous-hd", args.device, audit=args.part == "audit")
