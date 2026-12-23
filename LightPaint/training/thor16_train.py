"""Fit sparse support-conditioned corrections and verify existing fixed controls.

The training objective cannot access masks or image IDs. Selection uses only
development. A separate audit runs once after freezing a head per class.
"""

import argparse
from pathlib import Path

import numpy as np
from thor14_train import backend
from thor15_metrics import CONTROLS
from thor16_check import PROOF
from thor16_data import (
    CLASSES,
    FUTURE,
    INDEX,
    PLAN,
    old,
    plan,
    private,
    require,
    verify,
)
from thor16_model import DOMAINS, Block, adjustments_for, network, predict, training


def fit_head(torch, arrays, device, mode, seed, cfg):
    torch.manual_seed(seed)
    model = network(torch, mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weightDecay"])
    data = [torch.as_tensor(x, device=device) for x in arrays]
    trend = []
    for epoch in range(cfg["epochs"]):
        if epoch == cfg["epochs"] * 2 // 3:
            for group in opt.param_groups:
                group["lr"] *= 0.3
        total = torch.zeros((), device=device)
        for take in torch.randperm(len(data[0]), device=device).split(cfg["batch"]):
            x, z, y, valid, w = [a[take] for a in data]
            opt.zero_grad(set_to_none=True)
            result = model(x, z)
            error = torch.nn.functional.smooth_l1_loss(result, y, beta=0.1, reduction="none")
            loss = ((error * valid).sum(1) / valid.sum(1) * w).mean()
            loss.backward()
            opt.step()
            total += loss.detach() * len(take)
        trend.append(float(total / len(data[0])))
    weights = model.export()
    with torch.inference_mode():
        test = model(data[0], data[1]).cpu().numpy()
    gap = float(np.abs(test - predict(weights, arrays[0], arrays[1])).max())
    require(np.isfinite(trend).all() and gap < 1e-5, "Export mismatch")
    info = dict(
        parameters=sum(p.numel() for p in model.parameters()),
        seed=seed,
        loss=trend,
        digest=old.sha(weights),
        numpyGap=gap,
    )
    print(mode, seed, "loss", trend[0], trend[-1], "gap", gap, flush=True)
    return weights, info


def fit(root, device):
    verify(root)
    folder = private(root)
    require(
        not any(
            (folder / name).exists()
            for name in ["lock.json", "training.json", "portrait-audit.npz", "ade-audit.npz"]
        ),
        "Study already fitted",
    )
    proof = old.load(folder / "identity-check.json")
    require(old.sha(proof) == PROOF, "Run thor16_check.py first")
    blocks = [Block(root, d, "train") for d in DOMAINS]
    arrays, support = training(blocks)
    for b in blocks:
        if b.domain == "portrait":
            support[b.domain]["assigned"] = {k: int((b.labels == k).sum()) for k in CLASSES}
            require(
                all(
                    n == plan()["training"]["maxRowsPerClass"]
                    for n in support[b.domain]["assigned"].values()
                ),
                "Unexpected class budget",
            )
    cfg = plan()["training"]
    torch = backend(device)
    provider = dict(provider=device, torch=str(torch.__version__))
    history = {}
    for mode in cfg["variants"]:
        rows = []
        heads = []
        for seed in cfg["seeds"]:
            weights, entry = fit_head(torch, arrays, device, mode, seed, cfg)
            heads.append(weights)
            rows.append(entry)
        old.write(folder / (mode + ".json"), heads, compact=True)
        history[mode] = rows
    if device == "cuda":
        provider.update(
            name=torch.cuda.get_device_name(),
            reservedMiB=int(torch.cuda.max_memory_reserved() // 2**20),
            peakMiB=int(torch.cuda.max_memory_allocated() // 2**20),
        )
        torch.cuda.empty_cache()
    old.write(
        folder / "training.json",
        dict(
            plan=PLAN, index=INDEX, identities=proof, history=history, support=support, device=provider
        ),
    )
    print("Fit completed", provider, flush=True)


def heads(folder, records, kind):
    w = old.load(folder / (kind + ".json"))
    require([old.sha(x) for x in w] == [r["digest"] for r in records["history"][kind]], "Changed head")
    return w


def score(block, output, key, subset=None, *, audit=False, panel=False):
    gate = plan()["gates"]
    sel = block.labels == key
    if subset is not None:
        sel = sel & subset
    groups = block.group[sel]
    n = len(set(groups))
    info = dict(
        regions=int(sel.sum()),
        groups=n,
        covered=int((sel & block.enabled).sum()),
        use=int((sel & block.use).sum()),
    )
    if not n:
        return dict(**info, passed=False, checks={"support": False}, score=-1e6)

    def measure(values):
        return old.metrics(groups, block.y[sel], values[sel, : block.dim])

    err, pin, cov = measure(output)
    checks = dict(
        support=info["covered"] >= gate["panelMinCovered"] if panel else n >= gate["minimumGroups"]
    )
    refs = {}
    for name, control in zip(CONTROLS, block.controls, strict=True):
        base, prior, original = measure(control)
        gains = old.change(err.mean(0), base.mean(0))
        score = float(gains.mean())
        quantile = float(old.change(pin, prior).mean())
        rec = dict(
            meanGain=score,
            targetGain=gains.tolist(),
            pinballGain=quantile,
            referenceMAE=base.mean(0).tolist(),
            referencePinball=prior.tolist(),
            referenceCoverage=original.tolist(),
        )
        if name == "1.4.0":
            rec["paired95"] = old.paired(base, err)
            rec["luma95"] = old.paired(base[:, :1], err[:, :1])
        refs[name] = rec
        if panel:
            if name == "1.4.0":
                checks["mean"] = score > 0
                checks["luma"] = float(gains[0]) > 0
        else:
            checks[name + "Mean"] = score >= gate["minMAE"]
            checks[name + "Luma"] = float(gains[0]) >= gate["minLuma"]
            checks[name + "Pinball"] = quantile >= gate["minPinball"]
            checks[name + "Targets"] = float(gains.min()) >= gate["minTarget"]
            if audit and name == "1.4.0":
                checks["paired"] = rec["paired95"][0] > gate["minLower95"]
    return dict(
        **info,
        passed=all(checks.values()),
        checks=checks,
        score=min(r["meanGain"] for r in refs.values()),
        controls=refs,
        MAE=err.mean(0).tolist(),
        pinball=pin.tolist(),
        coverage=cov.tolist(),
    )


def evaluation(blocks, deltas, key, blend, *, audit=False):
    rows = {
        b.domain: score(b, b.shifted(d, blend), key, audit=audit)
        for b, d in zip(blocks, deltas, strict=True)
    }
    return dict(
        sets=rows,
        score=min(r["score"] for r in rows.values()),
        passed=all(r["passed"] for r in rows.values()),
    )


def select(root):
    index = verify(root)
    folder = private(root)
    require(not (folder / "lock.json").exists(), "Selection already sealed")
    future = old.load(folder / "future.json")
    require(
        future["plan"] == PLAN and old.sha(future) == FUTURE and future["frames"],
        "Seal prospective accounts before selection",
    )
    record = old.load(folder / "training.json")
    require(record["plan"] == PLAN and record["index"] == INDEX, "Study changed after training")
    blocks = [Block(root, d, "development") for d in DOMAINS]
    cfg = plan()["training"]
    options = {key: {} for key in CLASSES}
    for mode in cfg["variants"]:
        ensemble = heads(folder, record, mode)
        updates = [adjustments_for(b, ensemble) for b in blocks]
        for strength in cfg["blend"]:
            for key in CLASSES:
                name = f"{mode}-{strength:.2f}"
                result = evaluation(blocks, updates, key, strength)
                options[key][name] = dict(mode=mode, strength=strength, **result)
                print(
                    "Development",
                    key,
                    name,
                    result["passed"],
                    [round(x["score"], 3) for x in result["sets"].values()],
                    flush=True,
                )
    selected = {}
    checks = {}
    for key, items in options.items():
        accepted = [k for k, v in items.items() if v["passed"]]
        best = max(accepted or list(items), key=lambda k: items[k]["score"])
        if accepted:
            selected[key] = best
        chosen = items[best]
        ensemble = heads(folder, record, chosen["mode"])
        fixed = evaluation(blocks, [b.proxy * np.asarray(cfg["scales"]) for b in blocks], key, 0.25)
        # Destroy spatial alignment while retaining the same count distribution.
        original = [b.counts.copy() for b in blocks]
        perm = np.random.default_rng(614).permutation(64)
        for b, raw in zip(blocks, original, strict=True):
            b.set_counts(raw[:, perm])
        scrambled = evaluation(
            blocks, [adjustments_for(b, ensemble) for b in blocks], key, chosen["strength"]
        )
        for b, raw in zip(blocks, original, strict=True):
            b.set_counts(raw)
        checks[key] = dict(key=best, fixedQuarterProxy=fixed, scrambled=scrambled)
    lock = dict(
        protocol=PLAN,
        stage="sealed",
        future=old.sha(future),
        trained=old.sha(record),
        development=old.sha(options),
        selected=selected,
    )
    output = dict(
        version=plan()["id"],
        protocol=plan(),
        counts=index["counts"],
        independent=future["summary"],
        fitting=record,
        development=options,
        controls=checks,
        lock=lock,
        audited=False,
        enabled=False,
    )
    old.write(folder / "result.json", output)
    old.write(folder / "lock.json", lock)
    print("Sealed", selected, flush=True)


def diagnostics(block, key, output):
    """Describe failure modes on the same held-out sample. No selection takes place."""
    rows = block.labels == key
    counts = block.counts.sum(1)
    bins = {
        "referenceUnavailable": rows & ~block.use,
        "smallOrMissing": rows & block.use & ~block.enabled,
        "activeUnderFivePct": rows & block.enabled & (counts < 116),
        "activeAtLeastFivePct": rows & block.enabled & (counts >= 116),
    }
    require(
        np.array_equal(sum(v.astype(int) for v in bins.values()), rows.astype(int)),
        "Overlapping diagnostics",
    )
    require(
        np.array_equal(output[rows & ~block.enabled], block.current[rows & ~block.enabled]),
        "Unexpected fallback shift",
    )

    def detail(mask):
        data = dict(rows=int(mask.sum()), groups=len(set(block.group[mask])))
        if data["groups"] < 6:
            return data
        y = block.y[mask, 0]
        base = block.current[mask, 0, 1]
        test = output[mask, 0, 1]
        ref = np.abs(y - base)
        err = np.abs(y - test)
        data.update(
            referenceLumaMAE=float(ref.mean()),
            candidateLumaMAE=float(err.mean()),
            medianAbsoluteError=float(np.median(err)),
            p90AbsoluteError=float(np.percentile(err, 90)),
            benefited=int((err < ref - 1e-5).sum()),
            worsened=int((err > ref + 1e-5).sum()),
            lumaBias=float((test - y).mean()),
        )
        return data

    return dict(all=detail(rows), byArea={k: detail(v) for k, v in bins.items()})


def panel_metrics(block, values, key, weights, strength):
    original = block.counts.copy()
    aux = values[key]
    support = np.asarray(aux["counts"], np.uint8)
    take = np.isin(block.index, np.asarray(aux["indices"])) & (block.labels == key)
    ids = aux["indices"]
    require(len(set(ids)) == len(ids) == int(take.sum()) == len(support), "Wrong panel sample set")
    aligned = np.stack([support[ids.index(int(i))] for i in block.index[take]])

    def assessment():
        return score(
            block,
            block.shifted(adjustments_for(block, weights), strength),
            key,
            take,
            audit=True,
            panel=True,
        )

    before = assessment()
    approx_valid = block.enabled[take].copy()
    approx_values = block.shifted(adjustments_for(block, weights), strength)[take, 0, 1].copy()
    merged = original.copy()
    merged[take] = aligned
    first = original[take].astype(float)
    second = aligned.astype(float)
    block.set_counts(merged)
    after = assessment()
    actual_valid = block.enabled[take].copy()
    actual_values = block.shifted(adjustments_for(block, weights), strength)[take, 0, 1]
    block.set_counts(original)
    overlap = float(np.minimum(first, second).sum() / max(1.0, np.maximum(first, second).sum()))
    diff = float(np.mean(np.abs(first - second).sum(1) / 2304.0))
    return dict(
        approximation=before,
        owner=after,
        histogramOverlap=overlap,
        meanChangedArea=diff,
        gainedSupport=int((~approx_valid & actual_valid).sum()),
        lostSupport=int((approx_valid & ~actual_valid).sum()),
        meanAbsoluteLumaDrift=float(np.abs(approx_values - actual_values).mean()),
        maximumLumaDrift=float(np.abs(approx_values - actual_values).max()),
        passed=after["passed"],
    )


def provenance(folder, block):
    from collections import Counter

    records = [
        old.load(path) for path in sorted((folder / (block.domain + "-audit-partial")).glob("*.json"))
    ]
    expected = block.info["support"]
    records_by_device = Counter(r["provider"] for r in records)
    require(
        len(records) == len({r["digest"] for r in records}) == expected["count"]
        and all(r["protocol"] == PLAN for r in records)
        and sorted(records_by_device) == sorted(expected["provider"]),
        "Partial batch missing",
    )
    return dict(
        processed=expected["count"],
        eligible=block.info["images"],
        regions=block.info["regions"],
        groups=block.info["groups"],
        providerCounts=dict(records_by_device),
        supportDigest=expected["digest"],
    )


def audit(root):
    verify(root, audit=True)
    folder = private(root)
    report = old.load(folder / "result.json")
    require(report["lock"]["trained"] == old.sha(report["fitting"]), "Edited record")
    blocks = [Block(root, d, "audit") for d in DOMAINS]
    panel = old.load(folder / "owner.json")
    require(panel["lock"] == old.sha(report["lock"]), "Changed panel study")
    results = {}
    for key, name in report["lock"]["selected"].items():
        chosen = report["development"][key][name]
        ensemble = heads(folder, report["fitting"], chosen["mode"])
        full = evaluation(
            blocks, [adjustments_for(b, ensemble) for b in blocks], key, chosen["strength"], audit=True
        )
        actual = {
            b.domain: panel_metrics(b, panel["groups"][b.domain], key, ensemble, chosen["strength"])
            for b in blocks
        }
        passed = full["passed"] and all(v["passed"] for v in actual.values())
        detail = {
            b.domain: diagnostics(b, key, b.shifted(adjustments_for(b, ensemble), chosen["strength"]))
            for b in blocks
        }
        results[key] = dict(proxy=full, panel=actual, descriptive=detail, passed=passed)
        print(
            "Independent",
            key,
            "proxy",
            full["passed"],
            "panel",
            [r["passed"] for r in actual.values()],
            "combined",
            passed,
            flush=True,
        )
    parity = old.load(folder / "node-parity.json")
    require(parity["lock"] == old.sha(report["lock"]), "Run the matching development integration check")
    report.update(
        audited=True,
        confirmation=results,
        panelSummary=panel["summary"],
        runtimeParity=parity,
        auditInputs={b.domain: provenance(folder, b) for b in blocks},
        diagnosticsNote="Unweighted, descriptive rows by coarse support. Luma is an 8-bit display-code difference, not physical lux or an assessment of artistic quality. Area comes from B2 proxy counts. Suppress strata with fewer than six groups. These summaries do not change the decision.",
    )
    old.write(folder / "result.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["fit", "select", "audit"])
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    if args.action == "fit":
        fit(args.root, args.device)
    elif args.action == "select":
        select(args.root)
    else:
        audit(args.root)
