"""Mixed-domain Pyrois experiment. Frozen models and manifests, local GPU only."""

import argparse
import time
from pathlib import Path

# Bootstrap Apollo before loading binary dependencies.
import pyrois_train as core  # isort: skip

import numpy as np
import pyrois as py
import pyrois_data as data
import pyrois_evaluate as measure
import pyrois_v11_data as addon
import torch

ARGS = addon.CFG["training"]
SEED = addon.CFG["seed"]


def path(root):
    return root / "v11"


def check_archive(root):
    addon.check()
    if addon.CFG["prior"] != core.LOCK:
        raise ValueError("Old protocol mismatch")
    if data.sha(path(root) / "render.zip") != addon.SUBSET:
        raise ValueError("Wrong render subset")


def train_features(root):
    source = []
    for folder, kind, protocol in [
        (root, "train", core.LOCK),
        (path(root), "renderfit", addon.LOCK),
    ]:
        index = data.read(folder / "samples.json")
        if index["protocol"] != protocol or index["part"] != kind or index["provider"] != "CUDA":
            raise ValueError("Wrong training configuration")
        if index["manifest"] != data.sha(folder / f"located-{kind}.json"):
            raise ValueError("Different locations")
        source.append(index)
    sizes = [index["pixels"] for index in source]
    n = sum(sizes)
    # CPU-resident rows keep the GPU peak below the 1.0 fitting budget.
    x = torch.empty((n, py.WIDTH), dtype=torch.float32)
    logits = torch.empty((n, 7), dtype=torch.float32)
    target = torch.empty(n, dtype=torch.long)
    start = 0
    for folder, index in zip((root, path(root)), source, strict=True):
        for info in index["files"]:
            file = folder / "samples" / info["name"]
            if data.sha(file) != info["sha256"]:
                raise ValueError("Changed training chunk")
            with np.load(file, allow_pickle=False) as r:
                stop = start + len(r["target"])
                if (
                    stop - start != info["pixels"]
                    or not np.isfinite(r["x"]).all()
                    or not np.isfinite(r["score"]).all()
                ):
                    raise ValueError("Invalid feature arrays")
                x[start:stop].copy_(torch.from_numpy(r["x"]))
                logits[start:stop].copy_(torch.from_numpy(r["score"]))
                target[start:stop].copy_(torch.from_numpy(r["target"]))
                start = stop
    if start != n:
        raise ValueError("Wrong sample count")
    return x, logits, target, sizes, [{k: v for k, v in s.items() if k != "files"} for s in source]


def model_state(model):
    w = {"W": model[0].weight, "b": model[0].bias, "V": model[2].weight, "c": model[2].bias}
    return {
        "schema": py.SCHEMA,
        "version": addon.VERSION,
        "accepted": False,
        "base": py.BASE,
        "features": list(py.FEATURES),
        "outputs": list(py.NAMES),
        "hidden": ARGS["hidden"],
        "fraction": ARGS["fraction"],
        "weights": {key: v.detach().cpu().tolist() for key, v in w.items()},
    }


def fit(root):
    t = time.monotonic()
    x, z, target, sizes, source = train_features(root)
    start = sizes[0]
    counts = sum(sizes)
    h = ARGS["hidden"]
    dest = path(root)
    trials = []
    for multiplier in ARGS["syntheticLossMultipliers"]:
        torch.manual_seed(SEED)
        nn = torch.nn
        net = nn.Sequential(nn.Linear(py.WIDTH, h), nn.SiLU(), nn.Linear(h, 7))
        nn.init.zeros_(net[2].weight)
        nn.init.zeros_(net[2].bias)
        net = net.cuda().train()
        opt = torch.optim.AdamW(net.parameters(), lr=ARGS["learningRate"], weight_decay=0.005)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ARGS["epochs"], eta_min=0.0003)
        lossfn = nn.CrossEntropyLoss(reduction="none")
        log = []
        for epoch in range(ARGS["epochs"]):
            core.enforce()
            losses = []
            for idx in torch.randperm(counts, device="cpu").split(ARGS["batchSize"]):
                inp = x[idx].cuda()
                original = z[idx].cuda()
                y = target[idx].cuda()
                w = ((idx >= start).to(torch.float32) * (multiplier - 1.0) + 1.0).cuda()
                opt.zero_grad(set_to_none=True)
                adjusted = original + py.SLOPE * torch.tanh(net(inp))
                loss = (lossfn(adjusted, y) * w).sum() / w.sum()
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            schedule.step()
            log.append(float(torch.stack(losses).mean()))
            if epoch in (0, ARGS["epochs"] - 1):
                print(
                    "Mixed",
                    multiplier,
                    epoch + 1,
                    round(log[-1], 6),
                    round(time.monotonic() - t, 2),
                    flush=True,
                )
        net.eval()
        state = model_state(net)
        check = py.compile_model(state, experimental=True)
        with torch.inference_mode():
            sample = torch.cat([x[:2048], x[-2048:]])
            reference = py.SLOPE * torch.tanh(net(sample.cuda()))
            err = float(np.abs(reference.cpu().numpy() - check(sample.numpy())).max())
        if not err <= 1e-4:
            raise ValueError("Incompatible export")
        name = f"mix-{round(multiplier * 10)}"
        file = dest / (name + ".json")
        data.write(file, state)
        trials.append(
            {
                "name": name,
                "multiplier": multiplier,
                "sha256": data.sha(file),
                "maxParityError": err,
                "weightedLoss": log,
            }
        )
    report = {
        "protocol": addon.LOCK,
        "version": addon.VERSION,
        "sources": source,
        "candidates": trials,
        "seconds": round(time.monotonic() - t, 2),
        "device": core.stamp(),
    }
    data.write(dest / "mixed.json", report)
    print("Mixed fitting done", report["device"], flush=True)


def compare(root, part, states):
    return measure.evaluate(root, part, states, supplement=addon)


def validation(root):
    import pyrois_v11_report as audit

    dest = path(root)
    fit = data.read(dest / "mixed.json")
    if fit["protocol"] != addon.LOCK or (dest / "selection.json").exists():
        raise ValueError("Already locked, or stale protocol")
    states = {}
    for entry in fit["candidates"]:
        name = entry["name"]
        file = dest / (name + ".json")
        if data.sha(file) != entry["sha256"]:
            raise ValueError("Altered candidate")
        states[name] = data.read(file)
    report = {"fit": fit, "version": addon.VERSION, "protocol": addon.LOCK}
    for part in ("dev", "renderdev"):
        report[part] = compare(root, part, states)
        print(
            "Measured",
            part,
            report[part]["detected"],
            {k: round(v["meanIoU"], 5) for k, v in report[part]["delta"].items()},
            flush=True,
        )
    chosen, passed = audit.choose(report)
    report.update(choice=chosen, devPassed=passed)
    data.write(dest / "frozen.json", states[chosen])
    report["frozenSha256"] = data.sha(dest / "frozen.json")
    review = dest / "review.json"
    if review.exists():
        report["optionalVisualReviewSha256"] = data.sha(review)
    data.write(dest / "selection.json", report)
    print("Locked", chosen, passed, flush=True)


def confirm(root):
    import pyrois_v11_report as audit

    dest = path(root)
    report = data.read(dest / "selection.json")
    h = report["frozenSha256"]
    chosen = report["choice"]
    if (
        report["protocol"] != addon.LOCK
        or data.sha(dest / "frozen.json") != h
        or audit.choose(report) != (chosen, report["devPassed"])
    ):
        raise ValueError("Unverified selection")
    if not any(x["name"] == chosen and x["sha256"] == h for x in report["fit"]["candidates"]):
        raise ValueError("Wrong fit")
    frozen = data.read(dest / "frozen.json")
    previous = py.FILE.with_name("pyrois-1.0.0-rc.1.json")
    if data.digest(previous.read_bytes().replace(b"\r\n", b"\n")) != py.EXPERIMENTS["1.0.0-rc.1"]:
        raise ValueError("Prior model mismatch")
    states = {"prior": data.read(previous), chosen: frozen}
    for part in ("test", "rendertest", *addon.VIEWS):
        file = dest / (part + "-confirmation.json")
        if not file.exists():
            result = compare(root, part, states)
            result["confirmedSha256"] = h
            data.write(file, result)
        result = data.read(file)
        if result.get("confirmedSha256") != h:
            raise ValueError("Another candidate already tested")
        print(
            "Holdout",
            part,
            result["detected"],
            round(result["delta"][chosen]["meanIoU"], 5),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stages", nargs="+", choices=["prepare", "fit", "validation", "confirm"])
    args = p.parse_args()
    check_archive(args.root)
    core.setup()
    for stage in args.stages:
        if stage == "prepare":
            core.prepare(args.root, supplement=addon)
        elif stage == "fit":
            fit(args.root)
        elif stage == "validation":
            validation(args.root)
        elif stage == "confirm":
            confirm(args.root)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
