"""Cross-validate two locked Loki candidates on connected surface regions only.

GPU fitting and CPU reference refits run separately. No test images are
opened. Candidate choice uses out-of-building predictions from the original
eight development buildings. External runs require a separate selection file.
"""

import argparse
import math
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
from loki import (
    FEATURES,
    LABELS,
    LIMITS,
    MODELS,
    TARGETS,
    TREE,
    Q,
    buildings,
    digest,
    gain,
    improvement,
    load,
    make_model,
    matrix,
    metrics,
    np,
    pin_delta,
    predict,
    require,
    rnd,
    save,
    tree_model,
)
from loki_fresh_data import read, write
from loki_fresh_samples import COMMON, LOCK, config, dataset, names
from loki_hybrid import expected_bounds

BASE_FILE = MODELS / "loki.json"


def split_data(d, mask):
    return {k: v[mask] for k, v in d.items()}


def short(x):
    return np.column_stack([x[:, : len(FEATURES) - len(LABELS)], x[:, -len(LABELS) :]])


def design(x, mode):
    if mode == "geometry":
        x = np.column_stack([x[:, : len(COMMON)], x[:, -len(LABELS) :]])
    require(x.shape[1] == len(names(mode)), "Bad network layout")
    return x


def folds(d):
    group = sorted(set(d["building"]))
    require(len(group) == 8, "Expected the same eight development buildings")
    for b in group:
        mask = d["building"] == b
        train = split_data(d, ~mask)
        val = split_data(d, mask)
        require(not (set(train["scene"]) & set(val["scene"])), "Same scene on both sides")
        yield str(b), train, val, np.flatnonzero(mask)


def store_fold(file, idx, token, pred):
    tmp = file.with_suffix(".tmp")
    require(
        expected_bounds(pred) and pred.shape == (len(idx), len(TARGETS), 3), "Bad held out predictions"
    )
    with tmp.open("wb") as f:
        np.savez(f, idx=idx, token=token, lock=LOCK, pred=pred)
    tmp.replace(file)


def trees(sets, base):
    d = dataset(base)
    rows, audit = load(sets, ("train",))
    info = read(base / "components.json")
    require(info["audit"] == audit, "Wrong original training directory")
    fixed = matrix(rows["train"], {})
    for b, _, v, idx in folds(d):
        file = base / f"prior-{b}.npz"
        if file.exists():
            continue
        train = split_data({k: fixed[k] for k in ("x", "y", "building", "use")}, fixed["building"] != b)
        x = short(v["x"])
        pars, error = tree_model(train, x)
        val = {"x": x, "old": np.zeros((len(idx), 5, 3)), "use": np.ones(len(idx), bool)}
        pred = predict(val, make_model(TREE, pars))
        store_fold(file, idx, info["samples"], pred)
        print("Cross-fitting reference", b, len(idx), error, flush=True)


def normalize(x, y):
    m = len(LABELS)
    mean = np.zeros(x.shape[1])
    sd = np.full(x.shape[1], 0.5)
    mean[:-m] = np.median(x[:, :-m], axis=0)
    sd[:-m] = np.maximum(0.001, np.std(x[:, :-m], axis=0))
    center = np.median(y, axis=0)
    scale = np.maximum(1.0, np.mean(abs(y - center), axis=0))
    return {
        "mean": mean.tolist(),
        "std": sd.tolist(),
        "location": center.tolist(),
        "scale": scale.tolist(),
    }


def transform(x, norm):
    return np.clip((x - norm["mean"]) / norm["std"], -4, 4)


def weights(d):
    buildings = Counter(d["building"])
    regions = list(zip(d["scene"], d["label"], d["patch"], strict=True))
    copies = Counter(regions)
    n = Counter(r[:2] for r in copies)
    a = np.array(
        [
            (buildings[b] * n[r[:2]] * copies[r]) ** -0.5
            for b, r in zip(d["building"], regions, strict=True)
        ]
    )
    return a / a.mean()


def restore(v, norm):
    out = np.asarray(norm["location"])[None, :, None] + np.asarray(norm["scale"])[None, :, None] * v
    out = np.clip(out, 0, np.asarray(LIMITS)[None, :, None])
    out[:, 1] = np.maximum(out[:, 0], out[:, 1])
    return out


def replay(x, artifact):
    z = transform(design(x, artifact["mode"]), artifact["transform"])
    out = []
    for net in artifact["networks"]:
        h = z
        for i, layer in enumerate(net):
            h = h @ np.array(layer["w"]).T + layer["b"]
            if i < len(net) - 1:
                h = h / (1 + np.exp(-np.clip(h, -65, 65)))
        median, d, u = h.reshape(-1, 5, 3).transpose(2, 0, 1)
        out.append(np.stack([median - np.logaddexp(0, d), median, median + np.logaddexp(0, u)], axis=2))
    return restore(np.mean(out, axis=0), artifact["transform"])


def check_vram(minimum):
    utility = shutil.which("nvidia-smi")
    if utility:
        free = int(
            subprocess.check_output(
                [utility, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=15,
            ).splitlines()[0]
        )
        if free < minimum:
            raise SystemExit("Paused at GPU resource limit. Re-run after the other workload finishes.")


def fit(train, val, cfg, resource_guard=None):
    if resource_guard:
        resource_guard()
    else:
        check_vram(1950)
    import torch as T
    from torch import nn

    require(T.cuda.is_available(), "CUDA is mandatory for the registered candidates")
    T.set_num_threads(1)
    T.use_deterministic_algorithms(True)
    T.backends.cuda.matmul.allow_tf32 = False
    T.cuda.set_per_process_memory_fraction(210 * 2**20 / T.cuda.get_device_properties(0).total_memory)
    T.cuda.reset_peak_memory_stats()
    x = design(train["x"], cfg["mode"])
    y = train["y"]
    v = design(val["x"], cfg["mode"])
    norm = normalize(x, y)

    def on_gpu(a):
        return T.as_tensor(a, dtype=T.float32, device="cuda")

    tx = on_gpu(transform(x, norm))
    vy = on_gpu(transform(v, norm))
    target = on_gpu((y - norm["location"]) / norm["scale"])
    w = on_gpu(weights(train))
    quantiles = on_gpu(Q)
    balance = on_gpu([1, 2, 1])
    h1, h2 = cfg["widths"]
    models = []
    observed = []
    print(
        "CUDA",
        T.cuda.get_device_name(),
        cfg["version"],
        "train",
        len(tx),
        "export check",
        len(vy),
        flush=True,
    )
    for seed in cfg["seeds"]:
        T.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], h1),
            nn.SiLU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(h1, h2),
            nn.SiLU(),
            nn.Linear(h2, 15),
        ).cuda()
        opt = T.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.01, foreach=False)
        schedule = T.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=cfg["lr"] * 0.05)

        def output(batch, net=net):
            med, lo, hi = net(batch).reshape(-1, 5, 3).unbind(-1)
            return T.stack(
                [med - nn.functional.softplus(lo), med, med + nn.functional.softplus(hi)], dim=2
            )

        for epoch in range(cfg["epochs"]):
            if epoch % 16 == 0:
                if resource_guard:
                    resource_guard()
                else:
                    check_vram(1440)
            for t in T.randperm(len(tx), device="cuda").split(cfg["batch"]):
                opt.zero_grad(set_to_none=True)
                err = target[t].unsqueeze(-1) - output(tx[t])
                loss = (
                    T.maximum(quantiles * err, (quantiles - 1) * err) * w[t, None, None] * balance
                ).mean()
                loss.backward()
                opt.step()
            schedule.step()
        net.eval()
        with T.inference_mode():
            observed.append(output(vy).cpu().numpy().astype(np.float64))
        models.append(
            [
                {
                    "w": layer.weight.detach().cpu().numpy().astype(float).round(7).tolist(),
                    "b": layer.bias.detach().cpu().numpy().astype(float).round(7).tolist(),
                }
                for layer in net
                if isinstance(layer, nn.Linear)
            ]
        )
    artifact = {
        "format": "OysterLightLab/Loki/components/1",
        "version": cfg["version"],
        "mode": cfg["mode"],
        "lock": LOCK,
        "baseline": digest(BASE_FILE),
        "features": names(cfg["mode"]),
        "transform": norm,
        "networks": models,
        "targets": TARGETS,
        "limits": LIMITS,
    }
    expected = restore(np.mean(observed, axis=0), norm)
    pred = replay(val["x"], artifact)
    drift = float(np.max(np.abs(expected - pred)))
    require(drift < 0.002 and expected_bounds(pred), "Export changed the model")
    details = {
        "trainRows": len(tx),
        "checkRows": len(vy),
        "steps": len(cfg["seeds"]) * cfg["epochs"] * math.ceil(len(tx) / cfg["batch"]),
        "device": T.cuda.get_device_name(),
        "torch": T.__version__,
        "cuda": T.version.cuda,
        "maxExportDrift": drift,
        "peakMiB": round(T.cuda.max_memory_reserved() / 2**20, 2),
    }
    return pred, artifact, details


def nets(base):
    plan = config(base)
    d = dataset(base)
    info = read(base / "components.json")
    for cfg in plan["models"]:
        code = cfg["version"]
        for b, train, v, idx in folds(d):
            file = base / f"net-{code}-{b}.npz"
            if file.exists():
                continue
            pred, _, stats = fit(train, v, cfg)
            write(file.with_suffix(".json"), stats)
            store_fold(file, idx, info["samples"], pred)
            print("Completed", code, b, stats, flush=True)


def predictions(base, d, prefix):
    out = np.full((len(d["y"]), 5, 3), np.nan)
    token = read(base / "components.json")["samples"]
    details = {}
    for b, train, val, idx in folds(d):
        file = base / f"{prefix}-{b}.npz"
        with np.load(file, allow_pickle=False) as t:
            require(
                t["lock"].item() == LOCK and t["token"].item() == token and np.array_equal(t["idx"], idx),
                "Fold plan or inputs changed",
            )
            out[idx] = t["pred"]
        if prefix != "prior":
            stats = read(file.with_suffix(".json"))
            require(
                stats["trainRows"] == len(train["x"]) and stats["checkRows"] == len(val["x"]),
                "Wrong fold",
            )
            details[b] = stats
    require(expected_bounds(out), "Missing fold or disordered estimates")
    return out, details


def assess(d, old, net, blend, settings):
    cfg = settings["gates"]
    pred = old + (net - old) * blend
    before = metrics(d, old)
    after = metrics(d, pred)
    delta = gain(after["mae"], before["mae"])
    spatial = buildings(after, before)
    common = []
    grouped = {}
    for k in LABELS:
        selected = d["label"] == k
        if not selected.any():
            continue
        piece = {name: d[name][selected] for name in ["building", "scene", "y"]}
        n = len(set(piece["scene"]))
        m = len(set(piece["building"]))
        eligible = n >= cfg["minCommonScenes"] and m >= cfg["minCommonBuildings"]
        change = improvement(metrics(piece, pred[selected]), metrics(piece, old[selected]))
        grouped[k] = {"scenes": n, "buildings": m, "common": eligible, "meanGainPct": rnd(change)}
        if eligible:
            common.append(change)
    order = sorted(before["each"])
    picks = np.random.default_rng(cfg["seed"]).integers(0, len(order), (cfg["repetitions"], len(order)))

    def resample(score):
        return np.stack([score["each"][k][0] for k in order])[picks].mean(axis=1)

    interval = np.percentile(gain(resample(after), resample(before)).mean(axis=1), [2.5, 97.5])
    calibration = abs(after["coverage"] - 0.5) - abs(before["coverage"] - 0.5)
    pin = pin_delta(after, before)
    checks = {
        "meanGain": delta.mean() >= cfg["meanGainPct"],
        "allMetrics": delta.min() >= cfg["eachMinPct"],
        "pinball": pin >= cfg["pinballMinPct"] and after["pinball"].mean() <= before["pinball"].mean(),
        "improvedBuildings": sum(v > 0 for v in spatial.values()) >= cfg["improvedBuildingsMin"],
        "worstBuilding": min(spatial.values()) >= cfg["worstBuildingPct"],
        "mostMaterials": np.mean(np.asarray(common) > 0) >= cfg["commonMinImprovedShare"],
        "worstCommon": min(common) >= cfg["commonWorstPct"],
        "coverage": after["coverage"].min() >= cfg["minCoverage"]
        and after["coverage"].max() <= cfg["maxCoverage"],
        "calibration": calibration.max() <= cfg["maxIncreaseInAbsCoverageError"],
        "pairedBootstrap": interval[0] > cfg["bootstrapMin"],
        "ordered": expected_bounds(pred),
    }
    return {
        "blend": blend,
        "mae": [rnd(x) for x in after["mae"]],
        "gainPct": [rnd(x) for x in delta],
        "meanGainPct": rnd(delta.mean()),
        "pinballMeanGainPct": rnd(pin),
        "coverage": [rnd(x) for x in after["coverage"]],
        "byBuildingPct": {k: rnd(v) for k, v in spatial.items()},
        "commonMaterials": len(common),
        "improvedCommon": sum(float(v) > 0 for v in common),
        "worstCommonPct": rnd(min(common)),
        "byMaterial": grouped,
        "pairedIntervalPct": [rnd(z) for z in interval],
        "gates": {k: bool(v) for k, v in checks.items()},
        "passed": all(checks.values()),
    }


def select(base):
    dest = base / "selection.json"
    require(not dest.exists(), "Selection already sealed")
    plan = config(base)
    d = dataset(base)
    old, _ = predictions(base, d, "prior")
    first = metrics(d, old)
    report = {
        "protocol": LOCK,
        "branch": "Loki",
        "baseline": TREE,
        "baselineDigest": digest(BASE_FILE),
        "inputs": read(base / "components.json"),
        "targets": TARGETS,
        "referenceMAE": [rnd(v) for v in first["mae"]],
        "referenceCoverage": [rnd(v) for v in first["coverage"]],
        "selectionUnit": "eight original training buildings, equal after averaging input decisions",
        "folds": {},
        "results": [],
    }
    for cfg in plan["models"]:
        code = cfg["version"]
        values, details = predictions(base, d, "net-" + code)
        report["folds"][code] = details
        for ratio in plan["blend"]:
            rec = {"version": code, **assess(d, old, values, ratio, plan)}
            print(
                code,
                ratio,
                "delta",
                rec["meanGainPct"],
                "failed",
                [k for k, v in rec["gates"].items() if not v],
                flush=True,
            )
            report["results"].append(rec)
    passed = [r for r in report["results"] if r["passed"]]
    report["chosen"] = None
    if passed:
        best = max(r["meanGainPct"] for r in passed)
        candidates = [r for r in passed if r["meanGainPct"] >= best - 0.25]
        winner = min(candidates, key=lambda r: (r["version"], r["blend"]))
        report["chosen"] = {k: winner[k] for k in ("version", "blend", "meanGainPct")}
    write(dest, report)
    print("Sealed selection", report["chosen"])


def refit(base):
    require(not (base / "final.json").exists(), "Already locked")
    plan = config(base)
    decision = read(base / "selection.json")
    selected = decision["chosen"]
    require(
        selected and decision["protocol"] == LOCK and decision["baselineDigest"] == digest(BASE_FILE),
        "No eligible upgrade",
    )
    cfg = next(r for r in plan["models"] if r["version"] == selected["version"])
    d = dataset(base)
    _, artifact, info = fit(d, split_data(d, np.arange(512)), cfg)
    artifact["blend"] = selected["blend"]
    dest = base / "candidate.json"
    save(dest, artifact, True)
    report = {
        "protocol": LOCK,
        "selection": digest(base / "selection.json"),
        "candidate": digest(dest),
        "bytes": dest.stat().st_size,
        "fit": info,
        "sizePassed": dest.stat().st_size <= plan["externalGates"]["costLimitBytes"],
    }
    write(base / "final.json", report)
    print("Full fit", report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["trees", "nets", "select", "refit"])
    parser.add_argument("cache", type=Path)
    parser.add_argument("--sets", type=Path)
    opts = parser.parse_args()
    if opts.mode == "trees":
        require(opts.sets, "Original train split is required")
        trees(opts.sets, opts.cache)
    else:
        {"nets": nets, "select": select, "refit": refit}[opts.mode](opts.cache)
