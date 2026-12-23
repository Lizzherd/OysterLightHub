"""Train two mask-free Thor spatial adapters. Never fit on development or audit.

Use the existing Thor 1.3.1 prediction as a frozen reference. Each model
learns a class-conditioned correction to five medians and optionally learns
which image cells to attend to. No segmentation is required at deployment.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from thor14_data import CLASSES, TOKENS, access, old, plan, require
from thor14_evaluate import Block, adjustments, evaluate, predict

DOMAINS = ["portrait", "ade"]


def backend(device):
    os.environ["OYSTER_APOLLO_DEVICE"] = device
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["CUDA_MODULE_LOADING"] = "LAZY"
    import apollo_compute
    import torch

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        require(
            apollo_compute.ACTIVE == "cuda"
            and torch.cuda.is_available()
            and apollo_compute.cuda_room(620),
            "CUDA slot unavailable",
        )
        torch.cuda.set_per_process_memory_fraction(0.045)
    return torch


def network(torch, spec):
    nn = torch.nn

    class Correction(nn.Module):
        def __init__(self):
            super().__init__()
            local = spec["localUnits"]
            hidden = spec["hidden"]
            self.local = nn.Linear(len(TOKENS), local)
            self.query = nn.Parameter(torch.randn(len(CLASSES), local) * 0.35)
            self.head = nn.Linear(local + len(TOKENS) + 34 + len(CLASSES), hidden)
            self.out = nn.Linear(hidden, 5)
            nn.init.zeros_(self.out.bias)
            nn.init.normal_(self.out.weight, std=0.005)

        def forward(self, x, z, c):
            encoded = nn.functional.silu(self.local(x))
            logits = torch.sum(encoded * (c @ self.query)[:, None, :], dim=2) / (
                spec["localUnits"] ** 0.5
            )
            att = nn.functional.log_softmax(logits, dim=1)
            weight = torch.exp(att).unsqueeze(2)
            h = torch.cat([(encoded * weight).sum(1), (x * weight).sum(1), z, c], dim=1)
            result = self.out(nn.functional.silu(self.head(h)))
            return result, att

        def portable(self):
            def array(t):
                return t.detach().cpu().numpy().astype(np.float64).round(8).tolist()

            def linear(m):
                return [array(m.weight), array(m.bias)]

            return dict(
                local=linear(self.local),
                query=array(self.query),
                head=linear(self.head),
                out=linear(self.out),
            )

    return Correction()


def observations(blocks):
    """Mask locations enter only the optional auxiliary loss on training rows."""
    cfg = plan()["training"]
    output = []
    stats = {}
    for block in blocks:
        require(block.part == "train" and block.aux is not None, "Expected training-only measurements")
        use = block.use
        n = int(use.sum())
        people = block.domain == "portrait"
        scales = cfg["scales"]
        labels = np.zeros((n, 5), np.float32)
        supervision = np.zeros_like(labels)
        residual = block.y[use] - block.base[use, : block.dim, 1]
        labels[:, : block.dim] = residual / np.asarray(scales[: block.dim])
        supervision[:, : block.dim] = 1
        weight = old.weight(block.group[use])
        weight = (weight / weight.mean()) * (1 if people else cfg["publicWeight"])
        grid = block.tokens[block.key[use]]
        stats[block.domain] = dict(
            groups=len(set(block.group[use])),
            active=n,
            trainImages=len(set(block.key[use])),
            eligibleBeforeFilter=len(block.key),
            support={key: int((use & (block.labels == key)).sum()) for key in CLASSES},
        )
        output.append(
            (
                grid,
                block.z[use],
                np.eye(len(CLASSES), dtype=np.float32)[block.ids[use]],
                labels,
                supervision,
                block.aux[use],
                weight.astype(np.float32),
            )
        )
    arrays = [np.concatenate(a) for a in zip(*output, strict=True)]
    require(all(x.dtype == np.float32 and np.isfinite(x).all() for x in arrays), "Bad training data")
    return arrays, stats


def train(torch, arrays, device, variant, seed, settings):
    torch.manual_seed(seed)
    model = network(torch, settings).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=settings["learningRate"], weight_decay=settings["weightDecay"]
    )
    # Keep the full corpus in system memory. At most one minibatch is transferred per step.
    data = [torch.as_tensor(x, device="cpu") for x in arrays]
    score = []
    aux = settings["auxiliary"] if variant == "guided" else 0.0
    n = len(data[0])
    for epoch in range(settings["epochs"]):
        if epoch == int(settings["epochs"] * 0.75):
            for group in opt.param_groups:
                group["lr"] *= 0.3
        model.train()
        summed = torch.zeros(3, device=device)
        for rows in torch.randperm(n, device=device).cpu().split(settings["batch"]):
            x, z, c, y, s, guide, w = [a[rows].to(device) for a in data]
            opt.zero_grad(set_to_none=True)
            pred, attention = model(x, z, c)
            err = (torch.nn.functional.smooth_l1_loss(pred, y, reduction="none", beta=0.10) * s).sum(
                1
            ) / s.sum(1)
            spatial = -(guide * attention).sum(1)
            loss = ((err + aux * spatial) * w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                summed += torch.stack([(w * err).sum(), (w * spatial).sum(), w.sum()])
        score.append((summed[:2] / summed[2]).cpu().tolist())
    params = model.portable()
    model.eval()
    with torch.inference_mode():
        use = np.linspace(0, n - 1, min(n, 1024), dtype=int)
        x, z, c = [a[torch.as_tensor(use)].to(device) for a in data[:3]]
        result = model(x, z, c)[0].cpu().numpy()
        ref = predict(params, arrays[0][use], arrays[1][use], arrays[2][use].argmax(1))
    gap = float(np.abs(ref - result).max())
    require(gap < 1e-4 and np.isfinite(score).all(), "Numerical parity failed")
    report = dict(
        seed=seed,
        parameters=sum(p.numel() for p in model.parameters()),
        lossAndAttention=score,
        maximumExportGap=gap,
        weightsDigest=old.sha(params),
    )
    print(variant, seed, "first and final loss", score[0], score[-1], "parity", gap, flush=True)
    return params, report


def fit(root, device):
    job = root / "thor14"
    spec = plan()
    cfg = spec["training"]
    index = access(job)
    require(
        not any(
            (job / n).exists()
            for n in ["decision.json", "audit-masks", "ade-audit.npz", "portrait-audit.npz"]
        ),
        "Study sealed",
    )
    groups = [Block(root, domain, "train") for domain in DOMAINS]
    arrays, support = observations(groups)
    torch = backend(device)
    device_info = dict(provider=device, torch=str(torch.__version__))
    if device == "cuda":
        device_info["name"] = torch.cuda.get_device_name()
        device_info["freeBeforeMiB"] = torch.cuda.mem_get_info()[0] // 2**20
    print("Fitting", device_info, "rows", len(arrays[0]), flush=True)
    history = {}
    for variant in cfg["variants"]:
        params = []
        history[variant] = []
        for seed in cfg["seeds"]:
            data, trace = train(torch, arrays, device, variant, seed, cfg)
            params.append(data)
            history[variant].append(trace)
        old.write(job / f"{variant}.json", params, compact=True)
    if device == "cuda":
        device_info["peakAllocatedMiB"] = int(torch.cuda.max_memory_allocated() // 2**20)
        device_info["peakReservedMiB"] = int(torch.cuda.max_memory_reserved() // 2**20)
        torch.cuda.empty_cache()
    record = dict(
        index=old.sha(index), plan=old.sha(spec), training=support, history=history, device=device_info
    )
    old.write(job / "fitting.json", record)
    print("Training completed", device_info, flush=True)


def select(root):
    job = root / "thor14"
    spec = plan()
    index = access(job)
    require(
        not any(
            (job / n).exists()
            for n in ["decision.json", "audit-masks", "ade-audit.npz", "portrait-audit.npz"]
        ),
        "Study sealed",
    )
    trained = old.load(job / "fitting.json")
    require(
        trained["index"] == old.sha(index) and trained["plan"] == old.sha(spec),
        "Study changed after fitting",
    )
    candidates = {}
    blocks = [Block(root, domain, "development") for domain in DOMAINS]
    for variant in spec["training"]["variants"]:
        weights = old.load(job / f"{variant}.json")
        require(
            [old.sha(w) for w in weights] == [z["weightsDigest"] for z in trained["history"][variant]],
            "Candidate changed",
        )
        delta = [adjustments(weights, b) for b in blocks]
        print("Development", variant, flush=True)
        for blend in spec["training"]["blend"]:
            label = f"{variant}-{blend:.2f}"
            candidates[label] = dict(variant=variant, blend=blend, **evaluate(blocks, delta, blend))
    passed = [name for name, d in candidates.items() if d["passed"]]
    name = max(passed or list(candidates), key=lambda k: candidates[k]["score"])
    active = candidates[name]
    weights = old.load(job / (active["variant"] + ".json"))
    selected = dict(
        format=spec["format"],
        version="1.4.0",
        branch="Thor",
        variant=active["variant"],
        baseVersion=spec["baseline"],
        baseDigest=spec["sha256"],
        terms=TOKENS,
        classes=CLASSES,
        targets=spec["data"]["targets"],
        scales=spec["training"]["scales"],
        blend=active["blend"],
        heads=weights,
        planDigest=old.sha(spec),
        support=trained["training"],
    )
    old.write(job / "selected.json", selected, compact=True)
    lock = {
        "stage": "sealed" if passed else "rejected",
        "pass": bool(passed),
        "name": name,
        "index": old.sha(index),
        "digest": old.sha(selected),
    }
    print("Selected", lock, flush=True)
    summary = dict(
        format="OysterLightLab/ThorSpatialValidation/1",
        version=selected["version"],
        decision=lock,
        experiment=trained,
        development=candidates,
        sources=index,
        enabled=False,
        audited=False,
        counts={
            k: old.load(job / f"{k}.json")
            for k in ["portrait-train", "ade-train", "portrait-development", "ade-development"]
        },
    )
    old.write(job / "result.json", summary)
    old.write(job / "decision.json", lock)


def audit(root):
    job = root / "thor14"
    access(job, True)
    report = old.load(job / "result.json")
    require(
        not report["audited"] and report["decision"] == old.load(job / "decision.json"),
        "Audit already done",
    )
    selected = old.load(job / "selected.json")
    blocks = [Block(root, domain, "audit") for domain in DOMAINS]
    delta = [adjustments(selected["heads"], b) for b in blocks]
    result = evaluate(blocks, delta, selected["blend"], detail=True)
    report.update(
        audited=True,
        audit=result,
        eligibleForReview=result["passed"],
        cosMasks=old.load(job / "cos-provider.json"),
    )
    report["counts"].update({k: old.load(job / f"{k}.json") for k in ["portrait-audit", "ade-audit"]})
    old.write(job / "result.json", report)
    print("Audit completed", result["checks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["fit", "select", "audit"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.root, args.device)
    elif args.action == "select":
        select(args.root)
    else:
        audit(args.root)
