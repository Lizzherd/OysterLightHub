"""Run the fixed Eous scene backbone from two independent fields of view.

This study stores only local inference outputs. An audit run is blocked until
weights and the development decision have been sealed. No labels are read here.
"""

import argparse
import os
from hashlib import sha256
from pathlib import Path

from eous_data import SPLIT_DIGESTS, cv, np, read, require, stamp, verified_plan, write

# isort: split
from eous import alternate


def model(device):
    if device == "cuda":
        os.environ["OYSTER_APOLLO_DEVICE"] = "cuda"
    else:
        os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
    import inference

    inference.THREADS = 2
    obj = inference.Models(adapters=False)
    if device == "cuda":
        require(inference.compute.name(obj.onnx("ade2")) == "CUDA", "Need an installed CUDA provider")
    return obj


def predict(net, rgb):
    a, p = net.scene(rgb)
    b, q, f, l = alternate(net, rgb)
    return dict(a=a, p=p, b=b, q=q, f=f, l=l)


def read_image(job, row):
    data = (job / "images" / (row["key"] + ".jpg")).read_bytes()
    require(sha256(data).hexdigest() == row["jpeg"], "Changed photograph")
    bgr = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def approved(job):
    decision = read(job / "lock.json")
    require(
        decision["stage"] == "locked"
        and decision["pass"]
        and decision["candidateDigest"] == stamp(read(job / "selected.json"))
        and decision["planDigest"] == stamp(verified_plan(job))
        and decision["splitDigest"] == stamp(read(job / "manifest.json")["audit"])
        and read(job / "manifest.json")["audit"]["content"] == SPLIT_DIGESTS,
        "Not eligible for audit",
    )
    report = read(job / "eous_validation.json")
    require(
        report["decision"] == decision
        and report["development"][decision["name"]]["passed"]
        and report["enabled"] is False,
        "Candidate inconsistent with development scores",
    )


def collect(job, device, audit=False):
    plan = verified_plan(job)
    parts = read(job / "manifest.json")
    split_names = ["audit"] if audit else ["train", "development"]
    if audit:
        approved(job)
        require(not read(job / "eous_validation.json")["audited"], "Audit already complete")
    net = None
    folder = job / "views"
    folder.mkdir(exist_ok=True)
    for name in split_names:
        rows = parts["items"][name]
        require(
            stamp(rows) == parts["audit"]["content"][name] == SPLIT_DIGESTS[name], "Wrong data partition"
        )
        hashes = {}
        for i, row in enumerate(rows, 1):
            path = folder / (row["key"] + ".npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as existing:
                    require(
                        str(existing["jpeg"]) == row["jpeg"]
                        and str(existing["plan"]) == stamp(plan)
                        and str(existing["device"]) == device,
                        "Stale cache",
                    )
            else:
                if net is None:
                    net = model(device)
                rgb = read_image(job, row)
                result = predict(net, rgb)
                actual = net.devices()
                require(actual == {"ade2": device.upper()}, "Incorrect device or fallback")
                if i == 1:
                    print("Active backend", actual, flush=True)
                tmp = path.with_suffix(".pending")
                with tmp.open("wb") as fp:
                    np.savez(fp, **result, jpeg=row["jpeg"], plan=stamp(plan), device=device)
                tmp.replace(path)
            hashes[row["key"]] = sha256(path.read_bytes()).hexdigest()
            if i % 50 == 0 or i == len(rows):
                print(name, i, len(rows), flush=True)
        write(job / (name + "-cache.json"), dict(device=device, hashes=hashes))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    cli.add_argument("--audit", action="store_true")
    args = cli.parse_args()
    collect(args.job, args.device, args.audit)
