"""Small Thor specialists. No image is uploaded and no release file is written."""

import argparse
from pathlib import Path

import numpy as np
from thor14_train import backend
from thor15_data import CLASSES, HERE, PLAN, access, old, plan, require
from thor15_metrics import decision, splits
from thor15_model import adjustments, examples, network, predict


def train(torch, arrays, device, mode, seed, cfg):
    torch.manual_seed(seed)
    model = network(torch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weightDecay"])
    data = [torch.as_tensor(x, device="cpu") for x in arrays]
    weight = cfg["auxiliary"] if mode == "teacher" else 0.0
    scores = []
    for epoch in range(cfg["epochs"]):
        if epoch == cfg["epochs"] * 3 // 4:
            for row in opt.param_groups:
                row["lr"] *= 0.3
        total = torch.zeros(3, device=device)
        for batch in torch.randperm(len(data[0]), device=device).cpu().split(cfg["batch"]):
            x, z, c, u, d, y, mask, guide, w = [a[batch].to(device) for a in data]
            opt.zero_grad(set_to_none=True)
            out, logp = model(x, z, c, u, d)
            error = (torch.nn.functional.smooth_l1_loss(out, y, beta=0.10, reduction="none") * mask).sum(
                1
            ) / mask.sum(1)
            spatial = -(guide * logp).sum(1)
            loss = ((error + weight * spatial) * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                total += torch.stack([(w * error).sum(), (w * spatial).sum(), w.sum()])
        scores.append((total[:2] / total[2]).cpu().tolist())
    params = model.export()
    model.eval()
    with torch.inference_mode():
        use = np.linspace(0, len(data[0]) - 1, min(len(data[0]), 512), dtype=int)
        result = model(*(a[torch.as_tensor(use)].to(device) for a in data[:5]))[0].cpu().numpy()
        ref = predict(params, *(a[use] for a in arrays[:5]))
    gap = float(np.abs(result - ref).max())
    require(gap < 1e-4 and np.isfinite(scores).all(), "Training or replay failure")
    info = dict(
        seed=seed,
        parameters=sum(p.numel() for p in model.parameters()),
        weights=old.sha(params),
        lossAndAttention=scores,
        maximumExportGap=gap,
    )
    print(mode, seed, "loss", scores[0], scores[-1], "replay", gap, flush=True)
    return params, info


def open_study(root):
    job = root / "thor15"
    index = access(job)
    require(
        not any(
            (job / name).exists()
            for name in ("locked.json", "ade-audit.npz", "portrait-audit.npz", "audit-masks")
        ),
        "Study already sealed",
    )
    return job, index


def fit(root, device):
    job, index = open_study(root)
    require(not (job / "fitting.json").exists(), "Weights already fixed")
    cfg = plan()["training"]
    arrays, support = examples(splits(root, "train"), cfg)
    torch = backend(device)
    detail = dict(provider=device, torch=str(torch.__version__))
    if device == "cuda":
        detail["name"] = torch.cuda.get_device_name()
        detail["freeBeforeMiB"] = torch.cuda.mem_get_info()[0] // 2**20
    print("Fitting", detail, support, flush=True)
    trace = {}
    for mode in cfg["models"]:
        heads = []
        trace[mode] = []
        for seed in cfg["seeds"]:
            weights, report = train(torch, arrays, device, mode, seed, cfg)
            heads.append(weights)
            trace[mode].append(report)
        old.write(job / f"{mode}.json", heads, compact=True)
    if device == "cuda":
        detail["peakAllocatedMiB"] = int(torch.cuda.max_memory_allocated() // 2**20)
        detail["peakReservedMiB"] = int(torch.cuda.max_memory_reserved() // 2**20)
        torch.cuda.empty_cache()
    report = dict(plan=PLAN, index=old.sha(index), support=support, trace=trace, device=detail)
    old.write(job / "fitting.json", report)
    print("Training completed", detail, flush=True)


def weights_for(job, training, mode):
    w = old.load(job / f"{mode}.json")
    require(
        [old.sha(x) for x in w] == [t["weights"] for t in training["trace"][mode]], "Candidate changed"
    )
    return w


def select(root):
    job, index = open_study(root)
    trained = old.load(job / "fitting.json")
    require(trained["plan"] == PLAN and trained["index"] == old.sha(index), "Study changed after fit")
    cfg = plan()["training"]
    blocks = splits(root, "development")
    reports = {name: {} for name in CLASSES}
    for mode in cfg["models"]:
        heads = weights_for(job, trained, mode)
        deltas = [adjustments(b, heads) for b in blocks]
        for strength in cfg["blend"]:
            key = f"{mode}-{strength:.2f}"
            for name in CLASSES:
                record = decision(blocks, deltas, name, strength)
                reports[name][key] = dict(mode=mode, strength=strength, **record)
                print(
                    name,
                    key,
                    record["passed"],
                    [round(r["minimum"], 3) for r in record["sets"].values()],
                    [[k for k, v in r["checks"].items() if not v] for r in record["sets"].values()],
                    flush=True,
                )
    selected = {}
    for name, options in reports.items():
        accepted = [k for k, row in options.items() if row["passed"]]
        if accepted:
            selected[name] = max(accepted, key=lambda k: options[k]["score"])
    lock = dict(
        plan=PLAN,
        manifest=index["manifest"],
        trained=old.sha(trained),
        development=old.sha(reports),
        selected=selected,
        stage="sealed",
    )
    report = dict(
        version=plan()["id"],
        protocol=plan(),
        manifest=index["manifest"],
        sources={k: index[k] for k in ("images", "excluded", "eligible", "categories", "counts")},
        fitting=trained,
        development=reports,
        lock=lock,
        audited=False,
        enabled=False,
    )
    old.write(job / "result.json", report)
    old.write(job / "locked.json", lock)
    print("Locked", selected, flush=True)


def audit(root):
    job = root / "thor15"
    access(job, True)
    report = old.load(job / "result.json")
    lock = old.load(job / "locked.json")
    require(
        not report["audited"]
        and lock == report["lock"]
        and lock["trained"] == old.sha(report["fitting"])
        and lock["development"] == old.sha(report["development"]),
        "Decision modified or already audited",
    )
    blocks = splits(root, "audit")
    results = {}
    for name, key in lock["selected"].items():
        row = report["development"][name][key]
        require(row["passed"], "Development gate failed")
        heads = weights_for(job, report["fitting"], row["mode"])
        results[name] = decision(blocks, [adjustments(b, heads) for b in blocks], name, row["strength"])
        print(name, key, results[name]["passed"], flush=True)
    report.update(audited=True, audit=results)
    old.write(job / "result.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["fit", "select", "audit"])
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    root = args.root.resolve()
    require(not root.is_relative_to(HERE.parents[1]), "Local-only research folder required")
    if args.action == "fit":
        fit(root, args.device)
    elif args.action == "select":
        select(root)
    else:
        audit(root)
