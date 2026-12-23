"""CUDA candidate for Loki. Validate only. Never use an already opened test to promote it."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
from loki import (
    FEATURES,
    LABELS,
    LIMITS,
    MODELS,
    OLD,
    STATIC,
    TARGETS,
    TREE,
    Q,
    buildings,
    digest,
    gain,
    gates,
    improvement,
    load,
    matrix,
    metrics,
    np,
    per_material,
    pin_delta,
    predict,
    require,
    rnd,
    save,
    static,
    summarize,
    weighted_train,
)
from loki_scene import EXTRA, expand

GPU = "1.3.0"
EXTENDED = "1.4.0"
SEEDS = (743, 1129, 2019)
BATCH = 1024
EPOCHS = 80
MiB = 1024**2


def features(train):
    x, y, w = weighted_train(train)
    n = x.shape[1] - len(LABELS)
    mu = np.zeros(x.shape[1])
    sd = np.full(x.shape[1], 0.5)
    mu[:n] = np.median(x[:, :n], axis=0)
    sd[:n] = np.maximum(1.0, x[:, :n].std(axis=0))
    center = np.median(y, axis=0)
    scale = np.maximum(1.0, np.mean(np.abs(y - center), axis=0))
    normal = {"mu": mu.tolist(), "sd": sd.tolist(), "center": center.tolist(), "scale": scale.tolist()}
    return normal, transform(normal, x), (y - center) / scale, w


def transform(norm, x):
    return np.clip((x - norm["mu"]) / norm["sd"], -4, 4)


def constrain(pred):
    pred = np.clip(pred, 0, np.asarray(LIMITS)[None, :, None])
    pred[:, 1] = np.maximum(pred[:, 1], pred[:, 0])
    return pred


def replay(x, artifact):
    norm = artifact["normal"]
    features = transform(norm, x)
    ensemble = []
    for layers in artifact["nets"]:
        t = features
        for i, layer in enumerate(layers):
            t = t @ np.asarray(layer["w"]).T + np.asarray(layer["b"])
            if i < len(layers) - 1:
                t = t / (1 + np.exp(-np.clip(t, -50, 50)))
        m, a, b = t.reshape(len(t), 5, 3).transpose(2, 0, 1)
        out = np.stack([m - np.logaddexp(a, 0), m, m + np.logaddexp(b, 0)], axis=2)
        ensemble.append(out)
    return constrain(
        np.asarray(norm["center"])[None, :, None]
        + np.asarray(norm["scale"])[None, :, None] * np.mean(ensemble, axis=0)
    )


def fit(train, val, names, version, *, hidden=(64, 48), seeds=SEEDS, epochs=EPOCHS):
    widths = (len(names), *hidden, len(TARGETS) * 3)
    import torch as T
    from torch import nn

    require(T.cuda.is_available(), "CUDA required for this experiment")
    device = T.device("cuda:0")
    T.set_num_threads(1)
    T.use_deterministic_algorithms(True)
    T.cuda.set_per_process_memory_fraction(
        144 * MiB / T.cuda.get_device_properties(device).total_memory, device
    )
    T.cuda.reset_peak_memory_stats(device)
    T.backends.cuda.matmul.allow_tf32 = False
    print(
        "GPU",
        T.cuda.get_device_name(device),
        T.__version__,
        T.version.cuda,
        "pid",
        os.getpid(),
        flush=True,
    )
    norm, x, y, w = features(train)
    checks = val["x"][val["use"]]

    def tensor(a):
        return T.as_tensor(a, dtype=T.float32, device=device)

    tx, ty, tw, inputs = map(tensor, (x, y, w, transform(norm, checks)))
    qs = tensor(Q)
    loss_weights = tensor([1.0, 2.0, 1.0])
    nets = []
    predictions = []
    for seed in seeds:
        T.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(widths[0], widths[1]),
            nn.SiLU(),
            nn.Linear(widths[1], widths[2]),
            nn.SiLU(),
            nn.Linear(widths[2], widths[-1]),
        ).to(device)
        optim = T.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01, foreach=False)

        def forward(batch, net=net):
            m, a, b = net(batch).reshape(-1, 5, 3).unbind(-1)
            return T.stack([m - nn.functional.softplus(a), m, m + nn.functional.softplus(b)], dim=2)

        for epoch in range(epochs):
            optim.param_groups[0]["lr"] = 0.00015 + 0.00285 * 0.5 * (
                1 + math.cos(math.pi * epoch / (epochs - 1))
            )
            for rows in T.randperm(len(tx), device=device).split(BATCH):
                optim.zero_grad(set_to_none=True)
                diff = ty[rows].unsqueeze(-1) - forward(tx[rows])
                loss = (
                    T.maximum(qs * diff, (qs - 1) * diff) * loss_weights * tw[rows, None, None]
                ).mean()
                loss.backward()
                optim.step()
            if (epoch + 1) % 40 == 0:
                print(
                    "seed",
                    seed,
                    "epoch",
                    epoch + 1,
                    "device",
                    loss.device,
                    "peak reserved MiB",
                    T.cuda.max_memory_reserved() / MiB,
                    flush=True,
                )
        with T.no_grad():
            predictions.append(forward(inputs).cpu().numpy().astype(float))
        layers = [
            {"w": n.weight.detach().cpu().tolist(), "b": n.bias.detach().cpu().tolist()}
            for n in net
            if isinstance(n, nn.Linear)
        ]
        nets.append(layers)
    artifact = {
        "model": "Loki",
        "version": version,
        "status": "validationOnly",
        "features": names,
        "targets": TARGETS,
        "quantiles": Q,
        "normal": norm,
        "nets": nets,
    }
    expected = constrain(
        np.asarray(norm["center"])[None, :, None]
        + np.asarray(norm["scale"])[None, :, None] * np.mean(predictions, axis=0)
    )
    err = float(np.max(np.abs(expected - replay(checks, artifact))))
    require(err < 0.001, "Float32 export mismatch")
    stats = {
        "device": T.cuda.get_device_name(device),
        "torch": T.__version__,
        "cuda": T.version.cuda,
        "seeds": seeds,
        "epochsEach": epochs,
        "batch": BATCH,
        "stepsEach": math.ceil(len(tx) / BATCH) * epochs,
        "trainingRows": len(tx),
        "validationRows": len(inputs),
        "layers": widths,
        "peakAllocatedMiB": rnd(T.cuda.max_memory_allocated() / MiB),
        "peakReservedMiB": rnd(T.cuda.max_memory_reserved() / MiB),
        "maxExportDifference": rnd(err),
    }
    return artifact, stats


def run(sets, output, extra):
    version = EXTENDED if extra else GPU
    path = output / f"loki-{version}.json"
    require(not path.exists(), "Choose a fresh candidate folder")
    frozen = MODELS / "loki.json"
    current = json.loads(frozen.read_text("utf8"))
    require(current["version"] == TREE, "Use the existing tree baseline")
    data, audit = load(sets)
    reference = static(data["train"])
    train, val = (matrix(data[k], reference) for k in ("train", "validation"))
    prior = predict(val, current)
    names = FEATURES
    if extra:
        measured = json.loads(extra.read_text("utf8"))
        require(measured["audit"] == audit and measured["extra"] == EXTRA, "Wrong extended features")
        keys = {r["key"] for split in data.values() for r in split}
        require(set(measured["scenes"]) == keys, "Training and validation only")
        for k, inputs in zip(["train", "validation"], [train, val], strict=True):
            expand(data[k], inputs, measured["scenes"], len(LABELS))
        names = FEATURES[: -len(LABELS)] + EXTRA + LABELS
    candidate, stats = fit(train, val, names, version)
    save(path, candidate, True)
    forecasts = val["old"].copy()
    take = val["use"]
    forecasts[take] = replay(val["x"][take], json.loads(path.read_text("utf8")))
    results = summarize(
        val, {OLD: val["old"], STATIC: val["static"], TREE: prior, version: forecasts}, validation=True
    )
    active, contender = metrics(val, prior), metrics(val, forecasts)
    gate = gates(contender, active, metrics(val, val["static"]))
    report = {
        "branch": "Loki",
        "version": version,
        "status": "validationOnly",
        "deployed": TREE,
        "scope": "Three validation buildings only. No test was opened by this candidate.",
        "training": stats,
        "targets": TARGETS,
        "audit": audit,
        "validation": results,
        "candidateSha256": digest(path),
        "deployedSha256": digest(frozen),
        "versusDeployed": {
            "meanGainPct": rnd(improvement(contender, active)),
            "gainByTargetPct": [rnd(v) for v in gain(contender["mae"], active["mae"])],
            "gainByBuildingPct": {k: rnd(v) for k, v in buildings(contender, active).items()},
            "meanPinballGainPct": rnd(pin_delta(contender, active)),
            "checksWithDeployedAsOld": gate,
        },
        "validationByMaterial": per_material(val, forecasts),
    }
    if extra:
        report["extraFeatureDigest"] = digest(extra)
    save(output / ("loki-gpu-scene.json" if extra else "loki-gpu.json"), report)
    print("Validation only", results[version], report["versusDeployed"], stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scene", type=Path, help="Use locked additional scene features")
    args = p.parse_args()
    run(args.sets, args.output, args.scene)
