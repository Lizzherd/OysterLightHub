"""Bounded NumPy replay for review. This module is never imported by Apollo."""

import argparse
from pathlib import Path
from time import perf_counter

import aethon_v12_fit as fit
from aethon_v12_data import UNIFORM, digest, get, groups, np, read, require, write


def logits(x):
    outputs = []
    for start in range(0, len(x), fit.PIXELS):
        part = x[start : start + fit.PIXELS]
        w, h = fit.SIZE if len(part) == fit.PIXELS else (len(part), 1)
        z = part.T.reshape(36, h, w)
        result = fit.aethon.fuse(z[:18], z[18:])
        require(
            fit.aethon.active_version() == fit.VERSION and result is not None,
            "Unexpected runtime fallback",
        )
        outputs.append(result.reshape(15, -1).T)
    return np.concatenate(outputs)


def profile(out):
    decision = read(out / "selection.json")
    p = out / "candidate.json"
    require(decision["eligible"] and digest(p) == decision["sha256"], "Locked candidate required")
    loaded = fit.load_candidate(p)
    records = groups(out)["fit"][:32]
    x = np.concatenate([get(out, "fit", row["key"])[0][:UNIFORM] for row in records]).astype("f")
    original = fit.candidate_scores(x, loaded)
    reassembled = logits(x)
    peak = float(np.max(np.abs(reassembled - original)))
    changed = int(np.sum(reassembled.argmax(1) != original.argmax(1)))
    require(peak < 1e-4 and changed == 0, "Replayed class changes on training rows")
    count = fit.PIXELS
    methods = [
        ("baseline", fit.base_scores),
        ("candidate", lambda x: fit.candidate_scores(x, loaded)),
        ("deployed", logits),
    ]
    times = {name: [] for name, _ in methods}
    for i in range(39):
        data = x[i * 807 : i * 807 + count]
        for name, method in methods[i % 3 :] + methods[: i % 3]:
            start = perf_counter()
            scores = method(data)
            ms = (perf_counter() - start) * 1000
            require(scores.shape == (count, 15) and np.isfinite(scores).all(), "Invalid logits")
            if i >= 6:
                times[name].append(ms)
    results = {
        "candidate": decision["sha256"],
        "bytes": p.stat().st_size,
        "checkedTrainingPixels": len(x),
        "maxLogitDifference": peak,
        "changedWinners": changed,
        "latencyScope": "single-thread NumPy, 22528 original training rows, no encoder or resizing",
        "measuredCalls": 33,
        "milliseconds": {
            name: {"median": round(np.median(v).item(), 4), "p95": round(np.percentile(v, 95).item(), 4)}
            for name, v in times.items()
        },
    }
    write(out / "replay.json", results)
    print(results, flush=True)


def verify_runtime(out):
    decision = read(out / "selection.json")
    p = out / "candidate.json"
    seal = read(out / "audit.json")
    require(
        seal["check"]["passed"]
        and decision["eligible"]
        and digest(p) == seal["candidate"] == decision["sha256"],
        "No approved audit pair",
    )
    require(fit.aethon.active_version() == fit.VERSION, "Enable Aethon 1.2.0 for deployment replay")
    loaded = fit.load_candidate(p)
    summaries = {}
    records = groups(out)
    for group in ("development", "audit"):
        changed = 0
        total = 0
        peak = 0.0
        for row in records[group]:
            x = get(out, group, row["key"])[0].astype("f")
            original = fit.candidate_scores(x, loaded)
            runtime = logits(x)
            peak = max(peak, float(np.max(abs(runtime - original))))
            changed += int((runtime.argmax(axis=1) != original.argmax(axis=1)).sum())
            total += len(x)
        require(
            total == fit.PIXELS * len(records[group]) and peak < 1e-4 and changed / total < 1e-6,
            "Runtime mismatch",
        )
        summaries[group] = {"pixels": total, "changedWinners": changed, "maxLogitDifference": peak}
        print(group, summaries[group], flush=True)
    write(
        out / "runtime.json",
        {
            "candidate": decision["sha256"],
            "checked": summaries,
            "note": "Runtime versus sealed float32 equations only. No labels used in deployment verification.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--verify", action="store_true", help="Check exported predictions only, without scoring labels"
    )
    args = parser.parse_args()
    if args.verify:
        verify_runtime(args.output)
    else:
        profile(args.output)
