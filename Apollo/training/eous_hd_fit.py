"""Train high-resolution gates, seal selection and use the disjoint audit once."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

from eous_hd_data import (
    PLAN_SHA,
    np,
    pixels,
    plan,
    read,
    require,
    resize,
    stamp,
    verify,
    write,
)
from eous_hd_metrics import Frame, compare, decide
from eous_hd_model import (
    MAP,
    TERMS,
    eligible,
    features,
    predict,
    reference,
    remap,
    scores,
)
from eous_hd_views import cache


def training(job, rows):
    cfg = plan()["training"]
    x, y, weight, counts = [], [], [], []
    for i, row in enumerate(rows, 1):
        rgb = pixels(job, row)
        views = cache(job, row, 1920)
        truth = reference(job, pixels(job, row, label=True))
        loc = eligible(views)
        right_old = MAP[views["a"].ravel()[loc]] == truth.ravel()[loc]
        right_new = MAP[views["b"].ravel()[loc]] == truth.ravel()[loc]
        candidates = np.flatnonzero(right_old ^ right_new)
        if not len(candidates):
            continue
        seed = int(sha256((row["image"] + str(cfg["seed"])).encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        take = rng.choice(candidates, min(cfg["perImage"], len(candidates)), replace=False)
        x.append(features(rgb, views, loc[take]))
        y.append(right_new[take].astype(np.float32))
        counts.append(len(take))
        weight.append(np.full(len(take), 1 / len(take), np.float32))
        if i % 20 == 0:
            print("HD training input", i, len(rows), flush=True)
    require(len(x) > 0, "Missing training disagreements")
    a, b, w = map(np.concatenate, [x, y, weight])
    require(a.shape == (len(b), len(TERMS)) and np.isfinite(a).all(), "Malformed training data")
    info = dict(
        frames=len(rows),
        usable=len(x),
        samples=len(a),
        perFrame=[min(counts), max(counts)],
        shareAlternate=float(np.average(b, weights=w)),
        sourceViews=read(job / "views-train.json"),
    )
    return a, b, w / w.mean(), info


def backend(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OYSTER_APOLLO_DEVICE"] = device
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    import apollo_compute
    import torch

    torch.set_num_threads(min(2, max(1, int(os.environ.get("OMP_NUM_THREADS", "2")))))
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        require(
            apollo_compute.ACTIVE == "cuda" and apollo_compute.cuda_room(1200), "CUDA room unavailable"
        )
        torch.cuda.set_per_process_memory_fraction(0.045)
    return torch


def estimate(torch, device, kind, x, y, w, *, cfg=None, terms=TERMS, protocol=PLAN_SHA):
    if cfg is None:
        cfg = plan()["training"]
    nn = torch.nn
    torch.manual_seed(cfg["seed"])
    center = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(0.05, x.std(0, dtype=np.float64).astype(np.float32))
    data = [torch.as_tensor(a, device="cpu") for a in [np.clip((x - center) / scale, -6, 6), y, w]]
    if kind == "linear":
        net = nn.Sequential(nn.Linear(x.shape[1], 1))
    elif kind == "silu16":
        net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.SiLU(), nn.Linear(16, 1))
    else:
        raise ValueError("Unknown architecture")
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["learningRate"], weight_decay=cfg["weightDecay"])
    trace = []
    for _ in range(cfg["epochs"]):
        total = torch.zeros((), device=device)
        for take in torch.randperm(len(y), device=device).cpu().split(cfg["batch"]):
            z, target, wt = [a[take].to(device) for a in data]
            opt.zero_grad(set_to_none=True)
            logits = net(z)[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target, weight=wt)
            loss.backward()
            opt.step()
            total += loss.detach() * len(take)
        trace.append(float(total / len(y)))
    layers = [
        dict(
            weight=layer.weight.detach().cpu().tolist(),
            bias=layer.bias.detach().cpu().tolist(),
            silu=kind == "silu16" and i == 0,
        )
        for i, layer in enumerate(net)
        if isinstance(layer, nn.Linear)
    ]
    weights = dict(
        terms=terms,
        center=center.tolist(),
        scale=scale.tolist(),
        layers=layers,
        kind=kind,
        protocol=protocol,
    )
    with torch.inference_mode():
        direct = torch.sigmoid(net(data[0][:4096].to(device))[:, 0]).cpu().numpy()
    gap = float(np.abs(direct - predict(weights, x[:4096], terms=terms)).max())
    require(gap < 3e-6 and np.isfinite(trace).all(), "Numeric replay failed")
    meta = dict(
        bce=trace,
        maximumGap=gap,
        parameters=sum(t.numel() for t in net.parameters()),
        digest=stamp(weights),
    )
    print("Fitted", kind, "BCE", trace[0], trace[-1], "gap", gap, flush=True)
    return weights, meta


def fit(job, device):
    info = verify(job)
    require(
        not (job / "training.json").exists() and not (job / "lock.json").exists(),
        "Fitting already finished",
    )
    x, y, w, summary = training(job, info["rows"]["train"])
    torch = backend(device)
    summary.update(provider=device, torch=str(torch.__version__), history={})
    for kind in plan()["training"]["variants"]:
        weights, meta = estimate(torch, device, kind, x, y, w)
        write(job / (kind + ".json"), weights)
        summary["history"][kind] = meta
    if device == "cuda":
        summary.update(
            name=torch.cuda.get_device_name(),
            reservedMiB=int(torch.cuda.max_memory_reserved() // 2**20),
            peakMiB=int(torch.cuda.max_memory_allocated() // 2**20),
        )
        torch.cuda.empty_cache()
    write(job / "training.json", summary)


def evaluate(job, rows, weights, choices, *, audit=False):
    results = {k: {} for k in choices}
    controls = {}
    for size in (1920, 1800):
        outputs = {k: [] for k in choices}
        raw = []
        existing = []
        for i, row in enumerate(rows, 1):
            rgb = resize(pixels(job, row), size)
            truth = reference(job, resize(pixels(job, row, label=True), size, label=True))
            views = cache(job, row, size)
            loc, candidates = scores(rgb, views, weights)
            item = Frame(truth, views["a"], row["sequence"])
            raw.append(item.evaluate(views["a"], views["p"]))
            current = loc[candidates["linear100"] >= 0.65]
            existing.append(item.evaluate(*remap(views, current)))
            for name, (kind, threshold) in choices.items():
                take = loc[candidates[kind] >= threshold]
                outputs[name].append(item.evaluate(*remap(views, take)))
            if i % 10 == 0:
                print("HD", size, i, len(rows), flush=True)
        controls[str(size)] = compare(raw, existing)
        for key, rows_for_candidate in outputs.items():
            result = decide(compare(raw, rows_for_candidate), controls[str(size)], audit=audit)
            results[key][str(size)] = result
            print(
                "HD comparison",
                size,
                key,
                result["passed"],
                result["delta"],
                [k for k, v in result["checks"].items() if not v],
                flush=True,
            )
    merged = {}
    for key, values in results.items():
        merged[key] = dict(
            kind=choices[key][0],
            threshold=choices[key][1],
            resolutions=values,
            passed=all(r["passed"] for r in values.values()),
            score=min(r["score"] for r in values.values()),
        )
    return merged, controls


def select(job):
    manifest = verify(job)
    require(not (job / "lock.json").exists(), "Study already sealed")
    history = read(job / "training.json")
    cfg = plan()["training"]
    weights = {key: read(job / f"{key}.json") for key in cfg["variants"]}
    for key, value in weights.items():
        require(
            stamp(value) == history["history"][key]["digest"] and value["protocol"] == PLAN_SHA,
            "Changed weights",
        )
    choices = {f"{k}-{t:.2f}": (k, t) for k in weights for t in cfg["thresholds"]}
    dev, control = evaluate(job, manifest["rows"]["development"], weights, choices)
    accepted = [key for key, row in dev.items() if row["passed"]]
    name = max(accepted or list(dev), key=lambda k: dev[k]["score"])
    pick = dev[name]
    candidate = dict(weights=weights[pick["kind"]], threshold=pick["threshold"])
    lock = dict(
        protocol=PLAN_SHA,
        stage="locked",
        name=name,
        passed=pick["passed"],
        selected=stamp(candidate),
        development=stamp(dev),
    )
    result = dict(
        version=plan()["id"],
        design=plan(),
        index=manifest["summary"],
        training=history,
        development=dev,
        researchLinear=control,
        lock=lock,
        enabled=False,
        audited=False,
    )
    write(job / "selected.json", candidate)
    write(job / "result.json", result)
    write(job / "lock.json", lock)
    print("HD lock", lock, flush=True)


def audit(job):
    manifest = verify(job, audit=True)
    selected = read(job / "selected.json")
    weights = selected["weights"]
    result = read(job / "result.json")
    name = result["lock"]["name"]
    kind = weights["kind"]
    held, control = evaluate(
        job,
        manifest["rows"]["audit"],
        {kind: weights},
        {name: (kind, selected["threshold"])},
        audit=True,
    )
    result.update(audited=True, confirmation=held[name], researchLinearConfirmation=control)
    write(job / "result.json", result)
    print("HD confirmed", held[name]["passed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=["fit", "select", "audit"])
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = cli.parse_args()
    job = args.root / "eous-hd"
    if args.action == "fit":
        fit(job, args.device)
    elif args.action == "select":
        select(job)
    else:
        audit(job)
