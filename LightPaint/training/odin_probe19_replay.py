"""CPU reproduction of development-only predictions saved during CUDA training.

One fixed exposure per development scene (166 observations). Compare both
seeds across all seven confidence cutoffs. This verifies numerical agreement
without opening audit, official, train or probe images. No model is deployed.
"""

import argparse
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import odin_probe19_review as review
from odin_probe19_review import base, color, distribution, fit, require


def sample(root, version):
    cache = root / "cache"
    base.split_counts(cache, "dev")
    rows = sorted((cache / "dev").glob("*.npz"))
    data = []
    indices = []
    for i, p in enumerate(rows):
        slot = i % 25
        if version == "1.9.0":
            with np.load(p, allow_pickle=False) as f:
                part = f["x"]
        elif version == "1.9.1":
            part = color.color.verify_file(root / "rgb19" / "dev" / p.name, p)
        elif version == "1.9.2":
            part = distribution.detail.verify_file(root / "detail19" / "dev" / p.name, p)
        else:
            raise ValueError("Unknown architecture")
        data.append(part[slot].copy())
        indices.append(25 * i + slot)
    return np.stack(data), indices


def load_model(torch, path, name, version, head, member):
    seed = member["seed"]
    e = head["epoch"]
    record = member["epochs"][e - 1]
    file = path / f"{name}-{seed}-{e}.npz"
    require(sha256(file.read_bytes()).hexdigest() == record["weights"], "Invalid local checkpoint")
    if version == "1.9.0":
        net = fit.model.graph(torch, name)
    elif version == "1.9.1":
        net = color.graph(torch, name)
    elif version == "1.9.2":
        net = distribution.graph(torch)
    else:
        raise ValueError("Wrong model")
    with np.load(file, allow_pickle=False) as bundle:
        net.load_state_dict({k: torch.from_numpy(bundle[k]) for k in bundle.files}, strict=True)
    return net


def replay(root, version):
    require(version in review.PLANS and version != "1.8.0", "No such version")
    torch = fit.env("cpu")
    plan = review.PLANS[version]
    folder = root / review.FOLDERS[version]
    raw = fit.load(folder / "development.json")
    require(
        raw["plan"] == plan and raw["backend"] == "cuda" and raw["heldoutOpened"] is False, "Run changed"
    )
    head = min(raw["experiments"], key=lambda row: row["grid"][0]["mae"]["candidate"])
    branch, epoch, mix = head["branch"], head["epoch"], head["ordinalMix"]
    data, indices = sample(root, version)
    prediction = reference = 0
    started = time.perf_counter()
    for seed in plan["seeds"]:
        member = next(r for r in raw["runs"] if r["branch"] == branch and r["seed"] == seed)
        net = load_model(torch, folder, branch, version, head, member)
        array = np.load(folder / f"{branch}-{seed}-{epoch}.npy", allow_pickle=False)
        require(
            sha256(array.tobytes()).hexdigest() == member["epochs"][epoch - 1]["predictions"],
            "Reference changed",
        )
        if version == "1.9.0":
            pred = fit.model.predict(torch, net, torch.from_numpy(data))
        elif version == "1.9.1":
            pred = color.predict(torch, net, data, "cpu")
        else:
            pred = distribution.predict(torch, net, data, "cpu")
        prediction += pred / len(plan["seeds"])
        reference += array[indices] / len(plan["seeds"])
    seconds = time.perf_counter() - started

    def scalar(p):
        return p[:, 0] * (1 - mix) + p[:, 1] * mix

    a, b = scalar(prediction), scalar(reference)
    gap = np.abs(a - b)
    flips = int((np.sign(a) != np.sign(b)).sum())
    changes = [
        int(np.count_nonzero((np.abs(a) >= level) != (np.abs(b) >= level)))
        for level in base.POLICY["confidence"]
    ]
    return dict(
        version=version,
        branch=branch,
        epoch=epoch,
        ordinalMix=mix,
        scenes=len(indices),
        meanAbsoluteDifference=float(gap.mean()),
        maximumAbsoluteDifference=float(gap.max()),
        changedSign=flips,
        thresholdDisagreements=changes,
        seconds=round(seconds, 4),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("versions", nargs="+", choices=list(review.PLANS)[1:])
    opts = cli.parse_args()
    for version in opts.versions:
        print(replay(opts.root, version), flush=True)
