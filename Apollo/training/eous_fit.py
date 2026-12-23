"""Fit Eous using training pixels only, select on development, then audit once.

Writes candidate and decision artifacts under the specified local directory.
No project-wide settings, source images or deployed weights are changed.
"""

import argparse
import gc
import os
from pathlib import Path

from eous_data import SPLIT_DIGESTS, np, read, require, stamp, verified_plan, write
from eous_features import TERMS, positions, samples, sparse, training
from eous_metrics import Reference, compare, per_class
from eous_views import approved

# isort: split
from eous import gate


def estimate(x, y, kind, plan, device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    os.environ["OYSTER_APOLLO_DEVICE"] = device
    import apollo_compute
    import torch
    from torch import nn

    torch.set_num_threads(2)
    if device == "cuda":
        require(
            torch.cuda.is_available() and apollo_compute.ACTIVE == "cuda", "CUDA environment unavailable"
        )
    p = plan["learner"]
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(p["seed"])
    center = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std(0, dtype=np.float64).astype(np.float32), 0.05)
    tx = torch.as_tensor(x, device=device)
    z = ((tx - torch.as_tensor(center, device=device)) / torch.as_tensor(scale, device=device)).clamp(
        -6, 6
    )
    ty = torch.as_tensor(y, device=device)
    units = p["hidden"]
    if kind == "linear":
        model = nn.Sequential(nn.Linear(x.shape[1], 1))
    else:
        model = nn.Sequential(nn.Linear(x.shape[1], units), nn.SiLU(), nn.Linear(units, 1))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weightDecay"])
    history = []
    for epoch in range(p["epochs"]):
        total = torch.zeros((), device=device)
        for take in torch.randperm(len(z), device=device).split(p["batch"]):
            optimizer.zero_grad(set_to_none=True)
            pred = model(z[take])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(pred, ty[take])
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(take)
        history.append(float(total / len(y)))
    layers = [
        dict(
            weight=layer.weight.detach().cpu().tolist(),
            bias=layer.bias.detach().cpu().tolist(),
            silu=i == 0 and kind == "neural",
        )
        for i, layer in enumerate(model)
        if isinstance(layer, nn.Linear)
    ]
    with torch.inference_mode():
        target = torch.sigmoid(model(z[:4096])[:, 0]).cpu().numpy()
    weights = dict(
        format="OysterLightLab/Apollo/Eous/1",
        kind=kind,
        version="1.0.0-" + kind,
        terms=TERMS,
        center=center.tolist(),
        scale=scale.tolist(),
        weights=layers,
        baseSha256=plan["baseSha256"],
        planDigest=stamp(plan),
    )
    error = float(np.abs(target - gate(weights, x[:4096])).max())
    require(error < 3.0e-6 and np.isfinite(history).all(), "Deployment parity failed")
    return weights, dict(
        trainingBCE=history,
        gpuToNumpyGap=error,
        torch=str(torch.__version__),
        accelerator=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        parameters=sum(v.numel() for v in model.parameters()),
    )


def evaluate(job, choices, audit=False):
    """Calculate on all labeled pixels, including disagreements where both are wrong."""
    part = "audit" if audit else "development"
    base = []
    results = {k: [] for k in choices}
    for index, key, rgb, views, truth in samples(job, part):
        where = positions(views)
        x = sparse(rgb, views, where)
        a, p, b, q = (views[k] for k in ("a", "p", "b", "q"))
        ref = Reference(truth, a)
        base.append(ref.evaluate(a, p))
        score_map = {}
        for name, (kind, weights, threshold) in choices.items():
            if kind not in score_map:
                score_map[kind] = (
                    gate(weights, x) if weights is not None else q.flat[where] - p.flat[where]
                )
            prob = score_map[kind]
            loc = where[prob >= threshold] if weights is not None else where[prob > 0]
            chosen = a.copy()
            scores = p.copy()
            chosen.flat[loc] = b.flat[loc]
            scores.flat[loc] = q.flat[loc]
            results[name].append(ref.evaluate(chosen, scores))
        if (index + 1) % 50 == 0:
            print(
                part,
                "native scores",
                index + 1,
                "of",
                len(read(job / "manifest.json")["items"][part]),
                flush=True,
            )
    return base, results


def candidate(score):
    return score["gain"]["f1"] + score["gain"]["accuracy"], score["gain"]["mIoU"], score["threshold"]


def fit(job, device):
    plan = verified_plan(job)
    require(
        not (job / "lock.json").exists() and not (job / "audit-cache.json").exists(),
        "Use a new directory. Never refit a completed study in place.",
    )
    manifest = read(job / "manifest.json")
    require(manifest["audit"]["content"] == SPLIT_DIGESTS, "Partition mismatch")
    require(
        read(job / "train-cache.json")["device"] == device
        and read(job / "development-cache.json")["device"] == device,
        "Cached device mismatch",
    )
    models, reports = {}, {}
    x, y, stats = training(job)
    print("Eligible targets", stats, flush=True)
    for kind in ["linear", "neural"]:
        weights, summary = estimate(x, y, kind, plan, device)
        target = job / ("eous-" + kind + ".json")
        write(target, weights)
        models[kind] = read(target)
        reports[kind] = dict(**summary, digest=stamp(weights))
        print("Train", kind, summary["trainingBCE"][-1], "parity", summary["gpuToNumpyGap"], flush=True)
    del x, y
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()
    choices = {"fixed": ("fixed", None, 0.0)}
    for kind, coefficients in models.items():
        for t in plan["thresholds"]:
            choices[f"{kind}-{t:.2f}"] = (kind, coefficients, t)
    base, results = evaluate(job, choices)
    scored = {}
    for name, (kind, _, threshold) in choices.items():
        scored[name] = dict(**compare(base, results[name], plan), kind=kind, threshold=threshold)
        metric = scored[name]
        print(
            name,
            {k: round(v * 100, 4) for k, v in metric["gain"].items()},
            "misses",
            [k for k, v in metric["checks"].items() if not v],
            flush=True,
        )
    eligible = [k for k, s in scored.items() if s["passed"] and s["kind"] != "fixed"]
    lead = max(eligible or [k for k in choices if k != "fixed"], key=lambda k: candidate(scored[k]))
    most = scored[lead]
    selected = {**models[most["kind"]], "threshold": most["threshold"]}
    write(job / "selected.json", selected)
    decision = dict(
        stage="locked" if eligible else "rejected",
        planDigest=stamp(plan),
        splitDigest=stamp(manifest["audit"]),
        candidateDigest=stamp(selected),
        name=lead,
        **{"pass": bool(eligible)},
    )
    report = dict(
        format="OysterLightLab/Apollo/EousValidation/1",
        version=selected["version"],
        source=manifest["audit"],
        checkedPrior=manifest["priorCoverage"],
        training=stats,
        device=device,
        trainingModels=reports,
        development=scored,
        decision=decision,
        developmentClasses=per_class(base, results[lead]),
        audited=False,
        enabled=False,
    )
    write(job / "eous_validation.json", report)
    write(job / "lock.json", decision)
    print("Decision sealed", decision, flush=True)


def test(job):
    approved(job)
    plan = verified_plan(job)
    report = read(job / "eous_validation.json")
    require(not report["audited"] and report["decision"] == read(job / "lock.json"), "Inconsistent lock")
    data = read(job / "selected.json")
    require(read(job / "audit-cache.json")["device"] == report["device"], "Audit device changed")
    base, rows = evaluate(job, {"selected": (data["kind"], data, data["threshold"])}, audit=True)
    score = compare(base, rows["selected"], plan, audit=True)
    report.update(
        audited=True,
        audit=score,
        auditClasses=per_class(base, rows["selected"]),
        eligibleForReview=score["passed"],
    )
    write(job / "eous_validation.json", report)
    print("Audit", score["gain"], score["interval"], score["checks"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("action", choices=["fit", "audit"])
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    fit(args.job, args.device) if args.action == "fit" else test(args.job)
