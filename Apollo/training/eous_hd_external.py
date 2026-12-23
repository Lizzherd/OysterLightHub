"""Reserve previously untouched RELLIS sequences for exactly one fixed urban head.

Run after both development reports and eous_hd_transfer.py ROOT. The failed
local head remains rejected. Neither script can open its original audit.
Use `eous_hd_external.py ROOT seal`, then `eous_hd_external.py ROOT confirm`.
Aggregates alone can be verified using `eous_hd_external.py --review REPORT`.
"""

import argparse
import os
from pathlib import Path

from eous_hd_data import HERE, np, read, require, stamp, write
from eous_hd_metrics import Frame
from eous_hd_replay import candidate
from eous_hd_review import verify as urban_review
from eous_hd_transfer import urban_model
from eous_views import model, predict
from eous_wood_data import (
    MANIFEST,
    PLAN,
    authorized,
    pixels,
    reference,
    resized,
    source,
    spec,
)
from eous_wood_fit import MAP, apply, decide, eligible, eous, frozen, score
from eous_wood_review import verify as woodland_review

PROTOCOL = "48d52902e9c1fc6524c0a40196e52d8cf7291d63312f24fbc92d7533ab775b5b"


def design():
    cfg = read(HERE / "eous_hd_external_plan.json")
    require(
        stamp(cfg) == PROTOCOL and cfg["targetStudy"] == PLAN and not cfg["enabled"],
        "Transfer policy changed",
    )
    return cfg


def gates(row, linear, *, independent):
    verdict = decide(row.copy(), linear, audit=independent)
    checks = verdict["checks"].copy()
    checks["everyTarget"] = min(row["delta"]["iou"]) >= 0
    return dict(checks=checks, passed=all(checks.values()))


def qualify():
    cfg = design()
    urb = read(HERE / "eous_hd_validation.json")
    wood = read(HERE / "eous_wood_validation.json")
    cross = read(HERE / "eous_hd_transfer_validation.json")
    require(
        urban_review(urb)["confirmed"] and urb["lock"]["selected"] == cfg["candidate"],
        "Unexpected urban experiment",
    )
    require(
        not woodland_review(wood)["development"] and not wood["audited"],
        "Do not reuse an existing audit",
    )
    require(
        stamp(cross) == cfg["development"]
        and cross["urban"] == cfg["candidate"]
        and cross["woodland"] == wood["lock"]["weights"],
        "Unverified development transfer",
    )
    out = {}
    for side, entry in cross["woodlandDevelopment"].items():
        local = wood["development"][wood["lock"]["name"]]["resolutions"][side]
        require(
            entry["within"] == local["delta"] and entry["images"] == 20 and entry["groups"] == 1,
            "Changed fine-class study",
        )
        row = dict(images=entry["images"], counts=entry["counts"], delta=entry["transfer"])
        out[side] = gates(row, wood["researchLinear"][side], independent=False)
    require(
        set(out) == {"1800", "1920"} and all(x["passed"] for x in out.values()),
        "No qualified source head",
    )
    return dict(
        policy=PROTOCOL,
        manifest=MANIFEST,
        eligibility=out,
        selected=cfg["candidate"],
        target=cfg["targetStudy"],
        enabled=False,
    )


def check_private(job):
    lock = qualify()
    folder = job / "wood"
    require(
        read(folder / "result.json") == read(HERE / "eous_wood_validation.json")
        and not (folder / "views-audit.json").exists(),
        "Unexpected fine-class audit",
    )
    require(
        read(job / "development-transfer.json") == read(HERE / "eous_hd_transfer_validation.json"),
        "Unexpected transfer ledger",
    )
    rows = authorized(job)["rows"]["audit"]
    require(len(rows) == 29 and len({x["sequence"] for x in rows}) == 2, "Unrecognized challenge")
    head = candidate(job)
    require(stamp(head) == lock["selected"], "Changed HD candidate")
    return lock, rows, head


def seal(job):
    lock, rows, _ = check_private(job)
    target = job / "external"
    require(not target.exists(), "Transfer study already exists")
    for row in rows:
        require(
            not any((job / "wood/views").glob(row["key"] + "*")), "Held-out predictions already present"
        )
    target.mkdir()
    write(target / "lock.json", lock)
    print("One transfer study", stamp(lock), len(rows), flush=True)


def fixed_control(rgb, views):
    ids = eligible(views)
    values = np.empty(len(ids), np.float32)
    for j in range(0, len(ids), 49152):
        part = slice(j, j + 49152)
        values[part] = eous.gate(frozen(), eous.sparse(rgb, views, ids[part]))
    return apply(views, ids[values >= 0.65])


def verify(report):
    require(
        report["design"] == design()
        and report["lock"] == qualify()
        and report["enabled"] is False
        and report["gates"] == spec()["gates"],
        "Unexpected experiment",
    )
    require(set(report["results"]) == {"1800", "1920"}, "Expected both sizes")
    for row in report["results"].values():
        candidate = row["candidate"]
        fixed = row["control"]
        for item in (candidate, fixed):
            require(
                item["groups"] == len(item["sequences"]) == 2
                and item["images"] == 29
                and item["counts"]["person"] == 0,
                "Wrong evaluation population",
            )
            a, b, d = item["baseline"], item["candidate"], item["delta"]
            require(
                set(a) == set(b) == set(d)
                and all(np.allclose(np.asarray(b[k]) - a[k], d[k]) for k in d),
                "Unpaired metrics",
            )
            for stats in (a, b):
                require(
                    len(stats["iou"]) == 3 and np.isclose(stats["meanIoU"], np.mean(stats["iou"])),
                    "Unclear class mean",
                )
        require(
            candidate["baseline"] == fixed["baseline"]
            and row["decision"] == gates(candidate, fixed, independent=True),
            "Changed comparison",
        )
    result = all(r["decision"]["passed"] for r in report["results"].values())
    require(report["passed"] == result, "Incorrect decision")
    return dict(model=report["design"]["version"], independent=True, passed=result, enabled=False)


def friendly(row):
    return {k: v.tolist() if isinstance(v, (np.ndarray, np.generic)) else v for k, v in row.items()}


def confirm(job):
    lock, rows, head = check_private(job)
    dest = job / "external"
    require(read(dest / "lock.json") == lock and not (dest / "result.json").exists(), "Not eligible")
    os.environ["OYSTER_EOUS_ADAPTER"] = "0"
    os.environ["OYSTER_APOLLO_BASELINE"] = "1"
    os.environ["OYSTER_APOLLO_LOW_MEMORY"] = "1"
    net = None
    results = {}
    with source(job) as src:
        for side in (1920, 1800):
            baseline, control, urban = [], [], []
            for i, row in enumerate(rows, 1):
                key = stamp([stamp(lock), side, row["image"]])
                path = dest / (key + ".json")
                if path.exists():
                    item = read(path)
                    require(
                        item["source"] == key and item["digest"] == stamp(item["metrics"]),
                        "Invalid checkpoint",
                    )
                else:
                    if net is None:
                        net = model("cpu")
                    rgb = resized(pixels(src, row), side)
                    views = predict(net, rgb)
                    require(net.devices() == {"ade2": "CPU"}, "Unexpected provider")
                    a, p = views["a"], views["p"]
                    corrected = urban_model(rgb, views, head)
                    reference_head = fixed_control(rgb, views)
                    truth = resized(reference(src, row), side)
                    frame = Frame(truth, a, row["sequence"], mapping=MAP)
                    entries = [friendly(frame.evaluate(*v)) for v in ((a, p), reference_head, corrected)]
                    item = dict(source=key, digest=stamp(entries), metrics=entries)
                    partial = path.with_suffix(".pending")
                    write(partial, item)
                    partial.replace(path)
                for out, value in zip((baseline, control, urban), item["metrics"], strict=True):
                    require(value["sequence"] == row["sequence"], "Misaligned recording")
                    out.append(value)
                if i % 5 == 0 or i == len(rows):
                    print("Transfer", side, i, len(rows), flush=True)
            fixed = score(baseline, control)
            test = score(baseline, urban)
            results[str(side)] = dict(
                candidate=test, control=fixed, decision=gates(test, fixed, independent=True)
            )
    result = dict(
        design=design(),
        lock=lock,
        provider="cpu",
        results=results,
        enabled=False,
        gates=spec()["gates"],
        passed=all(r["decision"]["passed"] for r in results.values()),
    )
    print(verify(result), flush=True)
    write(dest / "result.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, nargs="?")
    cli.add_argument("action", choices=["seal", "confirm"], nargs="?")
    cli.add_argument("--review", type=Path)
    args = cli.parse_args()
    if args.review:
        print(verify(read(args.review)))
    elif not args.root or not args.action:
        cli.error("Supply ROOT and action")
    elif args.action == "seal":
        seal(args.root / "eous-hd")
    else:
        confirm(args.root / "eous-hd")
