"""One fixed B0 measurement on the new identity-disjoint COS audit only."""

import argparse
import os
from pathlib import Path

import background
from thor14_data import (
    B0_SHA256,
    Store,
    context,
    mask_file,
    pixels,
    regions,
    segment_labels,
)
from thor15_data import (
    CLASSES,
    RESERVED,
    access,
    cv,
    digest,
    np,
    old,
    require,
    write_rows,
)
from thor_audit import segmentation


def run(root, device):
    job = root / "thor15"
    info = access(job, True)
    folder = root / "sif-next/check-776"
    for name, value in RESERVED.items():
        require(digest(folder / name) == value, "Changed reserve")
    os.environ["OYSTER_APOLLO_DEVICE"] = device
    import apollo_compute
    import onnxruntime as ort

    expected = device.upper()
    if device == "cuda":
        require(apollo_compute.ACTIVE == "cuda" and apollo_compute.cuda_room(1500), "No CUDA slot")
    path = root / "segformer-b0/model.onnx"
    require(digest(path) == B0_SHA256, "Changed B0 model")
    engine = apollo_compute.session(ort, path, 2, force_cpu=device == "cpu")
    require(apollo_compute.name(engine) == expected, "Unexpected device")
    engine.disable_fallback()
    cv.setNumThreads(1)
    masks = job / "audit-masks"
    masks.mkdir(exist_ok=True)
    db = Store("portrait", "audit")
    keys, details = [], []
    rows, observations = (old.records(folder / name) for name in RESERVED)
    for i, (row, obs) in enumerate(zip(rows, observations, strict=True), 1):
        file = (root / row["file"]).resolve()
        require(
            file.is_relative_to(root.resolve())
            and digest(file) == obs["bytesHash"]
            and row["id"] == obs["id"],
            "Unexpected COS source",
        )
        keys.append([row["id"], row["author"], obs["bytesHash"]])
        rgb = pixels(root, row)
        require(context(rgb) == obs["scene"], "Changed luminance measurements")
        dest = mask_file(masks, row)
        if not dest.exists():
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(segmentation(engine, rgb))
            tmp.replace(dest)
        item = background.measure(masks, row, root)
        details.append(item)
        values = {k: v for k, v in item["background"].items() if k in CLASSES}
        if values:
            raw = cv.imdecode(np.fromfile(dest, np.uint8), cv.IMREAD_GRAYSCALE)
            observed = regions(*segment_labels(raw))
            support = {name: observed[name] for name in values}
        else:
            support = {}
        db.append(rgb, values, support, row["author"], obs["scene"])
        if i % 40 == 0:
            print("COS B0", expected, i, flush=True)
    require(
        old.sha(keys) == info["checked"]["newCOS"]["identities"]
        and apollo_compute.name(engine) == expected,
        "Changed audit or backend",
    )
    write_rows(job / "cos-targets.ndjson", details)
    old.write(
        job / "cos-provider.json",
        dict(device=expected, ort=ort.__version__, images=len(keys), model=B0_SHA256),
    )
    db.save(job)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = cli.parse_args()
    run(args.root, args.device)
