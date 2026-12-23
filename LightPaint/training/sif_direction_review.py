"""Confirm a frozen cheek-side candidate on a new-author set.

Only the preregistration and the aggregate result are public. Images, ledgers,
manual review notes, geometry and per-image measurements stay in the lab.
The new set does not change the Sif model, training folds or inference rules.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2 as cv
import extract
import near_duplicates as nd
import numpy as np
import sif
import sif_direction as side
from fit import counts, dedupe, weighted_quantile
from sif_samples import hash_file, locate, read, session

HERE = Path(__file__).resolve().parent
PLAN = HERE / "sif-direction-plan.json"
GROUPS = ["clean12-external", "clean12-base", "art-clean", "odin13-blind", "odin13-train"]
BANK_ROWS = 16384
QUERY_ROWS = 192


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    if path.suffix == ".ndjson":
        content = "".join(
            json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in value
        )
    else:
        content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp.write_text(content, "utf8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text("utf-8-sig"))


def check_inputs(root, lab):
    plan = load(PLAN)
    pair = (
        lab / "search.ndjson",
        root / "yunet.onnx",
        HERE / "sif_direction.py",
        lab.parent / "direction-1" / "candidate.npz",
    )
    hashes = [
        plan["candidates"]["sha256"],
        plan["detectorSha256"],
        plan["sourceSha256"],
        plan["snapshotSha256"],
    ]

    def check_hash(f):
        if f.suffix == ".py":
            return sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        return hash_file(f)

    if hash_file(lab / "preregistered.json") != hash_file(PLAN) or any(
        check_hash(f) != h for f, h in zip(pair, hashes, strict=True)
    ):
        raise ValueError("Frozen inputs differ")
    if (
        plan["candidate"] != "ordinalNet"
        or plan["protocol"] != side.POLICY
        or plan["strongDifferenceAtLeast"] != side.THRESHOLD
    ):
        raise ValueError("Mismatched protocol")
    return plan


def shared_authors(candidates, old):
    for key in ["author", "work", "id"]:
        if {r[key] for r in candidates} & {r[key] for r in old}:
            raise ValueError(f"Unexpected shared group: {key}")


def approve(root, lab):
    items = read(lab / "search.ndjson")
    if len(items) != len({p["id"] for p in items}) or len(items) != len({p["url"] for p in items}):
        raise ValueError("Duplicate shortlist identifiers")
    reviewed = set()
    rejected = set()
    reasons = Counter()
    for span, skips in load(lab / "quality.json").items():
        left, right = map(int, span.split("-"))
        window = set(range(left, right + 1))
        if window & reviewed:
            raise ValueError("Repeated review range")
        reviewed |= window
        for reason, indices in skips.items():
            if not set(indices) <= window or set(indices) & rejected:
                raise ValueError("Invalid review exclusions")
            reasons[reason] += len(indices)
            rejected.update(indices)
    if reviewed != set(range(len(items))):
        raise ValueError("Incomplete review")
    # If the subject's eligibility is unclear, omit other shots from the work.
    uncertain = {
        items[i]["work"]
        for block in load(lab / "quality.json").values()
        for i in block.get("uncertain", [])
    }
    out = []
    for i, item in enumerate(items):
        path = (root / item["file"]).resolve()
        if not path.is_relative_to(lab / "frames"):
            raise ValueError("Unexpected photo location")
        if i in rejected:
            continue
        if item["work"] in uncertain:
            reasons["sameUncertainWork"] += 1
            continue
        if not path.exists():
            reasons["missing"] += 1
            continue
        out.append(
            {k: item[k] for k in ["id", "source", "work", "author", "interest", "views", "file"]}
            | {"singleFrameChecked": True}
        )
    return out, dict(reasons)


def cuda_candidates(data, n_old):
    """Exact, bounded-memory GPU search for new-vs-all SIFT and scene pairs."""
    torch = side.torch
    lens = np.array([len(d) for d, _ in data])
    if n_old < 1 or not lens[n_old:].sum():
        raise ValueError("No descriptors to compare")
    owner = np.repeat(np.arange(len(lens)), lens)
    desc = np.vstack([d for d, _ in data])
    start = int(lens[:n_old].sum())
    queries = desc[start:]
    pairs = set()
    # CPU verification for a reproducible subset. Take the best three for
    # each descriptor as in near_duplicates.candidates, preserving self matches.
    check = queries[: min(32, len(queries))]
    ref = desc[: min(BANK_ROWS, len(desc))]
    lookup = {}
    for device in ["cpu", "cuda:0"]:
        a, b = torch.from_numpy(check).to(device), torch.from_numpy(ref).to(device)
        d = a.square().sum(1, keepdim=True) + b.square().sum(1)[None, :] - 2 * (a @ b.T)
        values, ids = torch.topk(d, 3, largest=False, sorted=True)
        lookup[device] = (values.cpu().numpy(), ids.cpu().numpy())
        del a, b, d, ids, values
    cpu, ci = lookup["cpu"]
    gpu, gi = lookup["cuda:0"]
    agree = (ci == gi).all(1)
    if not np.allclose(cpu, gpu, rtol=1e-5, atol=1e-5):
        raise ValueError("CPU/CUDA descriptor mismatch")
    diagnostics = {
        "checkQueries": len(check),
        "checkBankRows": len(ref),
        "cpuCudaTop3OrderedMatches": int(agree.sum()),
        "maxDistanceError": float(np.max(np.abs(cpu - gpu))),
        "newDescriptors": len(queries),
        "bankDescriptors": len(desc),
    }
    for mirror in [False, True]:
        q = queries
        if mirror:
            q = np.ascontiguousarray(
                queries.reshape(-1, 4, 4, 8)[:, ::-1, :][:, :, :, [0, 7, 6, 5, 4, 3, 2, 1]].reshape(
                    -1, 128
                )
            )
        query = side.tensor(q)
        qnorm = query.square().sum(1, keepdim=True)
        val = torch.full((len(query), 3), torch.inf, device="cuda:0")
        indices = torch.full((len(query), 3), -1, dtype=torch.long, device="cuda:0")
        for i in range(0, len(desc), BANK_ROWS):
            bank = side.tensor(desc[i : i + BANK_ROWS])
            norms = bank.square().sum(1)[None, :]
            for lo in range(0, len(query), QUERY_ROWS):
                sub = slice(lo, lo + QUERY_ROWS)
                d = query[sub] @ bank.T
                d.mul_(-2).add_(qnorm[sub]).add_(norms)
                v, idx = torch.topk(d, min(3, len(bank)), largest=False, sorted=True)
                all_values = torch.cat([val[sub], v], 1)
                all_ids = torch.cat([indices[sub], idx + i], 1)
                best, pos = torch.topk(all_values, 3, largest=False, sorted=True)
                val[sub] = best
                indices[sub] = torch.gather(all_ids, 1, pos)
                del d
            del bank
        distance = val.cpu().numpy()
        index = indices.cpu().numpy()
        j = 0 if mirror else 1
        a = owner[start:]
        b = owner[index[:, j]]
        eligible = (a != b) & (distance[:, j] < (0.77**2) * distance[:, j + 1])
        votes = Counter(zip(a[eligible].tolist(), b[eligible].tolist(), strict=True))
        pairs.update((max(i, j), min(i, j), mirror) for (i, j), n in votes.items() if n >= 5)
        del val, indices, query
    diagnostics["siftPairs"] = len(pairs)
    small = side.tensor(np.stack([p for _, p in data]))
    small = small - small.mean((1, 2), keepdim=True)
    small = small / torch.linalg.vector_norm(small, dim=(1, 2), keepdim=True).clamp(min=1e-4)
    for mirror in [False, True]:
        bank = (torch.flip(small, dims=[2]) if mirror else small).flatten(1)
        for lo in range(n_old, len(data), QUERY_ROWS):
            sim = small[lo : lo + QUERY_ROWS].flatten(1) @ bank.T
            idx = torch.nonzero(sim > 0.87).cpu().numpy()
            pairs.update((i + lo, j, mirror) for i, j in idx.tolist() if i + lo > j)
    diagnostics["totalPairs"] = len(pairs)
    return sorted(pairs), diagnostics


def audit(root, lab):
    plan = check_inputs(root, lab)
    cv.setNumThreads(1)
    cv.setRNGSeed(743)
    extract.DETECTOR = root / "yunet.onnx"
    frames, reasons = approve(root, lab)
    print("Reviewed", len(frames), reasons, flush=True)
    previous = [row for group in GROUPS for row in read(root / (group + ".ndjson"))]
    cache_rows = sum(len(read(root / (g + ".ndjson"))) for g in GROUPS[:3])
    odin = [row for p in (root / "odin-next").glob("*-odin.ndjson") for row in read(p)]
    ledger = read(lab / "search.ndjson")
    shared_authors(ledger, previous)
    shared_authors(ledger, odin)
    shared_authors(ledger, read(root / "odin-next" / "search-v13.ndjson"))
    if len(odin) != plan["authorExclusion"]["odinRows"]:
        raise ValueError("Reference manifests changed since registration")
    # The old recordings provide duplicate checks only. Never inspect their
    # light labels or re-evaluate the old held-out images in this experiment.
    references = [
        {k: v[k] for k in ("id", "hash", "mirror", "bytesHash")}
        for group in GROUPS
        for v in read(root / (group + "-obs.ndjson"))
    ]
    if [r["id"] for r in previous] != [r["id"] for r in references]:
        raise ValueError("Observation IDs changed")
    measured = [{"format": extract.SCHEMA, **extract.process((root, r))} for r in frames]
    omitted = Counter(r["excluded"] for r in measured if "excluded" in r)
    eligible = [r for r in measured if "field" in r]
    ref_ids = {r["id"] for r in previous}
    unique = [r for r in dedupe(references + eligible) if r["id"] not in ref_ids]
    accepted = {r["id"] for r in unique}
    screened = [row for row in frames if row["id"] in accepted]
    print("Eligible", len(eligible), "unique", len(screened), flush=True)
    cache = root / "odin-next" / "old-scenes.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as f:
            if list(f["ids"]) != [r["id"] for r in previous[:cache_rows]]:
                raise ValueError("Scene descriptor cache changed")
            data = list(zip(np.split(f["desc"], f["splits"]), f["small"], strict=True))
    else:
        data = [nd.describe((root, r)) for r in previous[:cache_rows]]
    data.extend(nd.describe((root, r)) for r in previous[cache_rows:] + screened)
    print("Descriptors ready", len(data), flush=True)
    start = perf_counter()
    pairs, gpu = cuda_candidates(data, len(previous))
    gpu.update(side.device_report())
    gpu["seconds"] = round(perf_counter() - start, 2)
    del data
    side.torch.cuda.empty_cache()
    print("Geometry proposals", gpu, flush=True)
    hits = []
    all_rows = previous + screened
    for i, j, mirror in pairs:
        a, b = nd.image(root, all_rows[i]), nd.image(root, all_rows[j])
        result = nd.compare(cv.flip(a, 1) if mirror else a, b)
        if result:
            hits.append(
                dict(later=all_rows[i]["id"], earlier=all_rows[j]["id"], mirror=mirror, **result)
            )
    drop = {row["later"] for row in hits}
    final = [r for r in screened if r["id"] not in drop]
    final_obs = [r for r in unique if r["id"] not in drop]
    if [r["id"] for r in final] != [r["id"] for r in final_obs]:
        raise ValueError("Final records diverged")
    save(lab / "geometry-duplicates.json", hits)
    save(lab / "global.ndjson", final)
    save(lab / "global-obs.ndjson", final_obs)
    audit = {
        "version": plan["version"],
        "manualOmissions": reasons,
        "reviewed": len(ledger),
        "decodedCandidates": len(frames),
        "detectorOrLayoutOmissions": dict(omitted),
        "referenceRows": len(previous),
        "byteOrHashOmissions": len(eligible) - len(unique),
        "geometryOmissions": len(drop),
        "geometry": gpu,
        "global": counts(final),
        "globalSha256": hash_file(lab / "global.ndjson"),
        "observationsSha256": hash_file(lab / "global-obs.ndjson"),
        "qualitySha256": hash_file(lab / "quality.json"),
        "faceReasons": dict(Counter(r.get("faceSkipped", "accepted") for r in final_obs)),
    }
    save(lab / "audit.json", audit)
    print(audit, flush=True)


def build_rows(root, lab):
    audit = load(lab / "audit.json")
    if (
        audit["qualitySha256"] != hash_file(lab / "quality.json")
        or audit["globalSha256"] != hash_file(lab / "global.ndjson")
        or audit["observationsSha256"] != hash_file(lab / "global-obs.ndjson")
    ):
        raise ValueError("Edited quality checks or measurements")
    detector = root / "yunet.onnx"
    rows = []
    manifest = []
    stats = Counter()
    frames = read(lab / "global.ndjson")
    observed = read(lab / "global-obs.ndjson")
    with session() as (contract, send):
        for photo, row in zip(frames, observed, strict=True):
            if photo["id"] != row["id"]:
                raise ValueError("Inconsistent measurement order")
            if "light" not in row:
                continue
            if hash_file(root / photo["file"]) != row["bytesHash"]:
                raise ValueError("Changed image data")
            bgr = nd.image(root, photo)
            face = locate(bgr, detector)
            if not face or abs(face["score"] - row["quality"]) > 0.00055:
                raise ValueError("Inconsistent detection")
            geo = side.geometry(face)
            if geo is None:
                stats["invalidGeometry"] += 1
                continue
            rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
            x = side.features(rgb, geo)
            signed = side.target(rgb, geo)
            if abs(abs(signed) - row["light"][0]) > 0.00051:
                raise ValueError("Changed target")
            for p, r in geo[6]:
                rgb[side.disk(rgb.shape, p, r)] = [62, 128, 119]
            if not np.array_equal(x, side.features(rgb, geo)):
                raise ValueError("Target overlap")
            stats["targetExclusionChecks"] += 1
            a = send(bgr, face)
            if a is None:
                stats["sifFallback"] += 1
            rows.append({**row, "x": x.tolist(), "delta": round(signed, 5), "sif": a})
            manifest.append(photo)
    save(lab / "faces.ndjson", manifest)
    save(lab / "faces-obs.ndjson", rows)
    return rows, stats, contract


def confirm(root, lab, output):
    cv.setNumThreads(1)
    plan = check_inputs(root, lab)
    rows, stats, contract = build_rows(root, lab)
    if len(rows) < plan["minimumFaces"]:
        print("Not enough confirmed faces. No assessment.", len(rows))
        return
    model = side.restore(lab.parent / "direction-1" / "candidate.npz")
    name = plan["candidate"]
    # Never calculate alternate candidate scores on the prospective set.
    torch = side.torch

    def ordinal(x):
        with torch.no_grad():
            return (
                torch.stack(
                    [
                        0.5
                        * (
                            side.signed_score(net, x, name)
                            - side.signed_score(net, x * side.tensor(side.MIRROR), name)
                        )
                        for net in model["nets"][name]
                    ]
                )
                .mean(0)
                .cpu()
                .numpy()
            )

    x = side.tensor([r["x"] for r in rows])
    z = ((x - model["mean"]) / model["std"]).clamp(-4.0, 4.0)
    scores = ordinal(z)
    reverse = ordinal(z * side.tensor(side.MIRROR))
    cutoff = plan["cutoff"]
    metrics = side.quantify(rows, scores, cutoff, bootstrap=True)
    flips = int(np.sum((abs(scores) >= cutoff) != (abs(reverse) >= cutoff)))
    metrics.update(
        maxFeatureFlipMismatch=float(np.max(abs(scores + reverse))), flippedTriggerMismatch=flips
    )
    passed = side.passes(metrics, plan["protocol"]) and flips == 0
    stable = passed and all(
        metrics[k + "Author95"][0] >= plan["protocol"][k] for k in ["rightSign", "strongCorrect"]
    )
    release = sif.ASSETS / "sif-model.json"
    current = load(release)
    prior = sif.release()
    if (
        contract["names"] != current["features"]
        or hash_file(release) != "fa4a22b4d23bbcc2927a0e16a7ea982549a17ad585115407d72e7a17d23dcbf6"
    ):
        raise ValueError("Release changed")
    before = sif.baseline(rows, prior)
    after = sif.predict_serialized(current, rows, before)
    compare = sif.comparison(rows, prior, before, after)
    report = {
        "version": plan["version"],
        "protocolSha256": hash_file(PLAN),
        "production": False,
        "fittedOnThesePictures": False,
        "audit": load(lab / "audit.json"),
        "faces": counts(rows),
        "faceDetails": dict(stats),
        "candidate": name,
        "threshold": cutoff,
        "metrics": metrics,
        "passedPointCriteria": bool(passed),
        "bothAuthorLowerBoundsPass": bool(stable),
        "device": side.device_report(),
        "release": {
            "version": current["version"],
            "sha256": hash_file(release),
            "maxNodeError": sif.check_vectors(current, rows, before, after),
            "comparison": compare,
        },
    }
    save(output, report)
    print(report["faces"], metrics, passed, stable)


def ranges(lab, output):
    """Descriptive author-balanced distributions from the confirmed release only."""
    public = load(lab / "sif-direction-confirmation.json")
    model = sif.ASSETS / "sif-model.json"
    if public["protocolSha256"] != hash_file(PLAN) or public["release"]["sha256"] != hash_file(
        model
    ):
        raise ValueError("Recheck original confirmation")
    rows = read(lab / "faces-obs.ndjson")
    if counts(rows) != public["faces"]:
        raise ValueError("Mismatched samples")
    prior = sif.release()
    previous = sif.baseline(rows, prior)
    forecast = sif.predict_serialized(load(model), rows, previous)
    if sif.comparison(rows, prior, previous, forecast) != public["release"]["comparison"]:
        raise ValueError("Inconsistent release measurements")
    observed = np.asarray([r["light"] for r in rows])
    weight = sif.balance(rows)
    describe = {
        "release": public["release"]["version"],
        "version": public["version"],
        "usage": "Post-hoc descriptive ranges only. Never convert quantiles to brush flow, color temperature or exposure.",
        "aggregation": "Across images, equal author weights. medianBand is the median of image P25, P50, P75 respectively.",
        "sourceSha256": hash_file(lab / "sif-direction-confirmation.json"),
        "images": len(rows),
        "authors": public["faces"]["authors"],
        "signals": {},
    }
    for j, name in enumerate(sif.NAMES):
        v = forecast[:, j, :]
        target = observed[:, j]
        describe["signals"][name] = {
            "medianBand": weighted_quantile(v, weight)[:, 1].round(2).tolist(),
            "observedP25P50P75": weighted_quantile(target[:, None], weight)[0].round(2).tolist(),
            "belowBand": round(float(weight @ (target < v[:, 0])), 5),
            "aboveBand": round(float(weight @ (target > v[:, 2])), 5),
        }
    save(output, describe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["audit", "confirm", "ranges"])
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    lab = root / "sif-next" / "side-dev2"
    if args.mode == "ranges":
        ranges(lab, args.output or lab / "sif-ranges.json")
        return
    side.gpu_setup()
    try:
        if args.mode == "audit":
            audit(root, lab)
        else:
            confirm(root, lab, args.output or lab / "sif-direction-confirmation.json")
    finally:
        side.torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
