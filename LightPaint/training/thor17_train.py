"""Fit once on historical training accounts, choose on the old development set only.

    python thor17_train.py ROOT fit --device cuda
    python thor17_train.py ROOT audit

The second command is unavailable without a positive development choice. It
uses the frozen method only, never a new sweep on COCO or supplemental photos.
"""

import argparse
import time
from pathlib import Path

from thor17_data import (
    PLAN,
    PUBLIC,
    SPEC,
    authorized,
    guard,
    office,
    old,
    require,
    worker,
)
from thor17_evaluate import ORDER, decide, score
from thor17_frames import implementation
from thor17_manual import references
from thor17_model import CFG, Cohort, cached, historical, numeric, predict, train


def persist(path, payload):
    """Only create a new record. A completed stage cannot be silently replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(old.load(path) == payload, "Refusing to replace a frozen study record")
    else:
        tmp = path.with_suffix(".part")
        old.write(tmp, payload)
        tmp.replace(path)


def calibrate(inputs, device):
    guard(start=True)
    import torch

    torch.set_num_threads(1)
    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA was requested")
        torch.cuda.set_per_process_memory_fraction(0.08)
        torch.cuda.reset_peak_memory_stats()
        if torch.cuda.mem_get_info()[0] < 1400 * 2**20:
            raise SystemExit(75)
    start = time.perf_counter()
    models = {}
    records = {}
    for mode in ("constant", "adaptive"):
        guard()
        models[mode], records[mode] = train(torch, inputs, mode, device)
    compute = dict(
        trainer=str(torch.__version__),
        device=device,
        processor=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        seconds=round(time.perf_counter() - start, 4),
        allocatedMiB=round(torch.cuda.max_memory_allocated() / 2**20, 3) if device == "cuda" else None,
        reservedMiB=round(torch.cuda.max_memory_reserved() / 2**20, 3) if device == "cuda" else None,
    )
    return models, records, compute


def fit(root, device):
    folder = office(root)
    require(
        not (folder / "selection.json").exists() and not (folder / "audit.json").exists(),
        "Decision sealed",
    )
    study = historical(root)
    train_block, dev = study["train"], study["development"]
    population = old.load(folder / "independent.json")
    require(population["plan"] == PLAN, "Independent membership not sealed before development")
    for split in ("train", "development"):
        require(
            study[split].support["groups"] == SPEC["population"][split]["publishers"], "Invalid accounts"
        )
    enough = train_block.support["active"] >= CFG["activeMinimum"]
    if enough:
        models, records, compute = calibrate(numeric(train_block), device)
    else:
        # The minimum limits fitting. The two fixed controls require no parameters.
        models, records, compute = {}, {}, None
    for mode, parameters in models.items():
        persist(folder / (mode + ".json"), parameters)
    sweep = {}
    for name in ORDER:
        if not enough and name in ("constant", "adaptive"):
            sweep[name] = dict(skipped="insufficient-active-training", passed=False)
            continue
        bands = predict(dev.features, name, models.get(name))
        result = score(dev, bands, "dev")
        sweep[name] = result
        print(
            name,
            round(result["controls"]["previous"]["meanGain"] * 100, 3),
            [k for k, v in result["checks"].items() if not v],
            flush=True,
        )
    decision = decide(sweep)
    report = dict(
        plan=PLAN,
        worker=worker(),
        implementation=implementation(),
        population=old.sha(population),
        membership=population["summary"],
        training=train_block.support,
        development=dev.support,
        fitted=records,
        compute=compute,
        candidates=sweep,
        selected=decision,
        enabled=False,
    )
    persist(folder / "development.json", report)
    record = dict(
        plan=PLAN,
        population=report["population"],
        development=old.sha(report),
        selected=decision,
        winner=records[decision]["digest"] if decision in records else None,
    )
    persist(folder / "selection.json", record)
    print(
        "Selection", decision, "training", train_block.support, "dev", dev.support, compute, flush=True
    )


def locked(root):
    authorized(root)
    folder = office(root)
    lock = old.load(folder / "selection.json")
    name = lock["selected"]
    model = old.load(folder / (name + ".json")) if name in ("constant", "adaptive") else None
    return lock, name, model


def application(rows, truth, groups, name, model):
    block = Cohort.create(rows, truth, groups)
    bands = predict(block.features, name, model)
    return dict(support=block.support, score=score(block, bands, "audit"))


def audit(root):
    folder = office(root)
    require(
        not (folder / "audit.json").exists(), "The independent measurement has already been recorded"
    )
    lock, name, model = locked(root)
    membership = old.load(folder / "independent.json")
    require(old.sha(membership) == lock["population"], "Different public cohort")
    rows = membership["images"]
    frames = cached(root, PUBLIC, rows)
    y = references(root, rows)
    eligible = [i for i, value in enumerate(y) if value is not None]
    large = [i for i in eligible if rows[i]["largestPerson"] >= 0.07]
    require(eligible, "No stable manual references")

    def evaluate(ids):
        if not ids:
            return None
        return application([frames[i] for i in ids], [y[i] for i in ids], ids, name, model)

    main = evaluate(eligible)
    report = dict(
        plan=PLAN,
        development=lock["development"],
        selected=name,
        frames=len(rows),
        unstable=len(rows) - len(eligible),
        main=main,
        largerPerson=evaluate(large),
        passed=main["score"]["passed"],
        enabled=False,
    )
    persist(folder / "audit.json", report)
    print(
        "Independent",
        name,
        "passed",
        report["passed"],
        "support",
        main["support"],
        "gain",
        main["score"]["controls"]["previous"]["meanGain"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=("fit", "audit"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()
    if args.action == "fit":
        fit(args.root, args.device)
    else:
        audit(args.root)
