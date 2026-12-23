"""Replay the first 30 development photos on CPU after Eous is locked.

Only the CUDA development cache and its original RGB inputs are compared.
Labels and audit images are never read. No candidate or threshold changes.
"""

import argparse
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

from eous_data import SPLIT_DIGESTS, np, read, require, stamp, verified_plan, write
from eous_features import positions, sparse
from eous_fit import gate
from eous_views import alternate, approved, model, read_image


def apply(weights, rgb, views):
    pos = positions(views)
    selected = pos[gate(weights, sparse(rgb, views, pos)) >= weights["threshold"]]
    ids = views["a"].copy()
    ids.flat[selected] = views["b"].flat[selected]
    require(np.array_equal(ids == 12, views["a"] == 12), "Unexpected person change")
    return ids


def replay(job):
    approved(job)
    plan = verified_plan(job)
    weights = read(job / "selected.json")
    rows = read(job / "manifest.json")["items"]["development"]
    require(stamp(rows) == SPLIT_DIGESTS["development"], "Unexpected partition")
    cache = read(job / "development-cache.json")
    require(cache["device"] == "cuda", "Requires CUDA development views")
    net = model("cpu")
    n = 30
    times = []
    labels = {"a": 0, "b": 0, "selected": 0}
    sums = {"p": 0.0, "q": 0.0}
    high = {"p": 0.0, "q": 0.0}
    total = 0
    selected = []
    for index, row in enumerate(islice(rows, n)):
        rgb = read_image(job, row)
        path = job / "views" / (row["key"] + ".npz")
        require(
            sha256(path.read_bytes()).hexdigest() == cache["hashes"][row["key"]], "Changed CUDA cache"
        )
        with np.load(path, allow_pickle=False) as d:
            require(
                str(d["device"]) == "cuda"
                and str(d["plan"]) == stamp(plan)
                and str(d["jpeg"]) == row["jpeg"],
                "Unexpected source",
            )
            reference = {k: d[k] for k in ("a", "b", "p", "q", "l", "f")}
        reference["selected"] = apply(weights, rgb, reference)
        begin = perf_counter()
        a, p = net.scene(rgb)
        first = perf_counter()
        b, q, f, l = alternate(net, rgb)
        extra = perf_counter()
        cpu = dict(a=a, p=p, b=b, q=q, f=f, l=l)
        cpu["selected"] = apply(weights, rgb, cpu)
        finish = perf_counter()
        if index:
            times.append([first - begin, extra - first, finish - extra, finish - begin])
        require(net.devices() == {"ade2": "CPU"}, "Unexpected compute provider")
        total += a.size
        for k in labels:
            mismatches = int(np.count_nonzero(reference[k] != cpu[k]))
            labels[k] += mismatches
            if k == "selected":
                selected.append(mismatches / a.size)
        for k in sums:
            diff = np.abs(reference[k] - cpu[k])
            sums[k] += float(diff.sum(dtype=np.float64))
            high[k] = max(high[k], float(diff.max()))
        if index % 5 == 4:
            print("CPU replay", index + 1, n, flush=True)
    import onnxruntime as ort

    result = dict(
        stage="development-portability-after-lock",
        source=plan["id"],
        sourceDigest=stamp(weights),
        images=n,
        pixels=total,
        selection="First 30 development images in locked hash order, no annotations.",
        provider=net.devices()["ade2"],
        ort=ort.__version__,
        mismatched=labels,
        absoluteMismatchRate={k: v / total for k, v in labels.items()},
        meanScoreGap={k: v / total for k, v in sums.items()},
        maxScoreGap=high,
        maxSelectedImageDisagreement=max(selected),
        selectedExactImages=int(sum(v == 0 for v in selected)),
        timingScope="CPU wall seconds, excluding JPEG I/O and the first warm-up image. 2 ORT intra-op threads.",
        medianSeconds=dict(
            zip(("scene", "alternate", "gate", "total"), np.median(times, axis=0).tolist(), strict=True)
        ),
    )
    write(job / "eous_portability.json", result)
    return result


def check_runtime(job):
    """Replay a range of RGB dimensions through the real, explicitly opted-in adapter."""
    import os
    from unittest.mock import patch

    import eous

    approved(job)
    weights = eous.load()
    require(
        weights == read(job / "selected.json"), "The installed asset differs from the tested candidate"
    )
    rows = read(job / "manifest.json")["items"]["development"]
    require(stamp(rows) == SPLIT_DIGESTS["development"], "Unexpected partition")
    cache = read(job / "development-cache.json")
    net = model("cpu")
    first = set()
    summary = []
    for row in rows:
        w, h = row["width"], row["height"]
        kind = (
            "panorama"
            if max(w, h) > 1.7 * min(w, h)
            else "portrait"
            if w < h
            else "square"
            if w == h
            else "small"
            if w <= 384
            else "landscape"
        )
        if kind in first:
            continue
        first.add(kind)
        rgb = read_image(job, row)
        base = net.scene(rgb)
        path = job / "views" / (row["key"] + ".npz")
        require(
            sha256(path.read_bytes()).hexdigest() == cache["hashes"][row["key"]], "Changed CUDA cache"
        )
        with np.load(path, allow_pickle=False) as d:
            reference = {k: d[k] for k in ("a", "b", "p", "q", "l", "f")}
        expected = apply(weights, rgb, reference)
        expected_p = np.where(expected == reference["a"], reference["p"], reference["q"])
        with patch.dict(os.environ, {"OYSTER_EOUS_ADAPTER": "1", "OYSTER_APOLLO_BASELINE": "0"}):
            require(eous.refine(net, rgb, base) is base, "Base mode changed")
            net.adapters = True
            labels, p = net.scene(rgb)
            status = net.eous_report
            tile, tile_p = net.scene(rgb, eous_full_frame=False)
            require(net.eous_report is status, "Tile replaced full-frame status")
            require(np.array_equal(tile, base[0]) and np.array_equal(tile_p, base[1]), "Tile modified")
            net.adapters = False
        require(net.eous_report["enabled"] and net.devices() == {"ade2": "CPU"}, "Adapter failed")
        changed = int(np.count_nonzero(base[0] != labels))
        require(changed == net.eous_report["changedPixels"], "Changed pixel count mismatch")
        require(np.array_equal((base[0] == 12), (labels == 12)), "Person labels changed")
        row = dict(
            kind=kind,
            width=w,
            height=h,
            changedPixels=changed,
            mismatchWithCuda=int(np.count_nonzero(expected != labels)),
            maxScoreGap=float(np.abs(expected_p - p).max()),
        )
        print(row, flush=True)
        summary.append(row)
    require(len(first) == 5, "Incomplete shape coverage")
    result = dict(
        sourceDigest=stamp(weights),
        stage="development-runtime-check",
        integration="Models.scene",
        tileIdentity=True,
        provider="CPU",
        format=weights["format"],
        version=weights["version"],
        summary=summary,
    )
    write(job / "eous_runtime.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument(
        "--release", action="store_true", help="Check opt-in runtime using installed weights"
    )
    args = parser.parse_args()
    print(check_runtime(args.job) if args.release else replay(args.job))
