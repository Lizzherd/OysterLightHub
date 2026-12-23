"""Odin 1.9.2. Single-image ordinal distribution of horizontal contrast.

Two seeds of a single local network. Bright-side disagreement weights affect
training loss only. Neither the image-wide contrast baseline nor other views
are supplied as inference features. Original development gates are unchanged.
"""

import argparse
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import odin_probe19_color as rgb
import odin_probe19_detail as detail
import odin_probe19_fit as old
import odin_probe_fit as base

PLAN = dict(
    **{
        k: rgb.PLAN[k]
        for k in (
            "reference",
            "controls",
            "seeds",
            "epochs",
            "ordinalMix",
            "trigger",
            "selection",
            "split",
            "optimizer",
            "precision",
        )
    },
    version="1.9.2",
    candidate=["distribution"],
    batch=30,
    features="384x192 protected RGB, local branch only. No absolute position path.",
    bins=[k / 20 for k in range(-5, 6)],
    target="Smooth ordinal cumulative contrasts plus X, vertical and sphere-level losses. Training only, 1.5x for strong X opposed to the image mean.",
)
require = old.require


def graph(torch):
    net = rgb.graph(torch, "local")
    net.head[-1] = torch.nn.Linear(64, 3 + len(PLAN["bins"]))
    return net


def train_weights(x, y):
    """Emphasize hard training cases where the right-left shortcut fails."""
    contrast, _ = base.layout(x)
    strong = np.abs(y[:, 0]) >= base.POLICY["minContrast"]
    return (1 + 0.5 * (strong & (contrast * y[:, 0] < 0))).astype(np.float32)


def objective(torch, net, pixels, labels, weights, thresholds):
    F = torch.nn.functional
    jitter = torch.rand((len(labels), 6), device=pixels.device)
    flip = jitter[:, 0] > 0.5
    x = torch.where(flip[:, None, None, None], pixels.flip(-1), pixels)
    gains = 0.9 + 0.2 * jitter[:, 1, None] + 0.08 * (jitter[:, 2:5] - 0.5)
    x = (x.pow(0.86 + 0.28 * jitter[:, 5, None, None, None]) * gains[:, :, None, None]).clamp(0, 1)
    direction = torch.where(flip, -labels[:, 0], labels[:, 0])
    output = net(x)
    err = torch.where(flip, -output[:, 0], output[:, 0]) - labels[:, 0] / 0.12
    pair = err.reshape(-1, 5)
    centered = (pair - pair.mean(1, keepdim=True)).flatten()

    def loss(gap):
        return F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none", beta=0.4)

    aux = 0.13 * loss(output[:, 1] - (labels[:, 1] + 0.14) / 0.09) + 0.10 * loss(
        output[:, 2] - (labels[:, 2] - 105.0) / 25.0
    )
    desired = torch.sigmoid((direction[:, None] - thresholds) / 0.008)
    cdf = F.binary_cross_entropy_with_logits(output[:, 3:], desired, reduction="none").mean(1)
    return ((loss(err) + 0.36 * loss(centered) + 0.95 * cdf) * weights + aux).mean()


def predict(torch, net, x, device):
    """Integrate the reflected conditional survival estimates at 0.05 spacing."""
    net.eval()
    results = []
    with torch.inference_mode():
        for first in range(0, len(x), 16):
            data = rgb.transfer(torch, x[first : first + 16], device)
            a, b = net(torch.cat([data, data.flip(-1)])).chunk(2)
            reg = 0.06 * (a[:, 0] - b[:, 0])
            ordinal = 0.025 * (a[:, 3:].sigmoid() - b[:, 3:].sigmoid()).sum(1)
            results.append(torch.stack([reg, ordinal], dim=1))
    return torch.cat(results).cpu().numpy().astype(float)


def run(torch, device, seed, folder, x, y, w, val, build):
    path = folder / f"distribution-{seed}.pt"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = graph(torch).to(device)
    cfg = PLAN["optimizer"]
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(PLAN["epochs"]), eta_min=cfg["final"])
    bins = torch.tensor(PLAN["bins"], device=device)
    records = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state["build"] == build and state["seed"] == seed, "Different training state")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["schedule"])
        rng.bit_generator.state = state["order"]
        torch.set_rng_state(state["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        records = state["records"]
    for e in range(len(records) + 1, max(PLAN["epochs"]) + 1):
        old.guard(torch, device)
        start = time.perf_counter()
        net.train()
        order = old.model.order(rng, len(x) // 25).reshape(-1)
        losses = []
        for i in range(0, len(order), PLAN["batch"]):
            if i % (PLAN["batch"] * 40) == 0:
                old.guard(torch, device)
            index = order[i : i + PLAN["batch"]]
            image = rgb.transfer(torch, x[index], device)
            opt.zero_grad(set_to_none=True)
            value = objective(
                torch,
                net,
                image,
                base.tensor(torch, y[index], device),
                base.tensor(torch, w[index], device),
                bins,
            )
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            losses.append(value.detach())
        sched.step()
        loss = float(torch.stack(losses).mean())
        require(np.isfinite(loss), "Non-finite objective")
        row = dict(epoch=e, loss=round(loss, 8))
        if e in PLAN["epochs"]:
            p = predict(torch, net, val, device)
            name = folder / f"distribution-{seed}-{e}.npz"
            row["weights"] = base.dump(net, name)
            np.save(name.with_suffix(".npy"), p, allow_pickle=False)
            row["predictions"] = sha256(p.tobytes()).hexdigest()
        row["seconds"] = round(time.perf_counter() - start, 4)
        records.append(row)
        tmp = path.with_suffix(".part")
        torch.save(
            dict(
                model=net.state_dict(),
                opt=opt.state_dict(),
                schedule=sched.state_dict(),
                order=rng.bit_generator.state,
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                seed=seed,
                build=build,
                records=records,
            ),
            tmp,
        )
        tmp.replace(path)
        print("Distribution", seed, e, "loss", row["loss"], "seconds", row["seconds"], flush=True)
    return dict(
        branch="distribution",
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
        epochs=records,
    )


def fit(cache, prior, source, folder, device):
    begin = time.perf_counter()
    require(not (folder / "development.json").exists(), "Existing distribution model")
    folder.mkdir(parents=True, exist_ok=True)
    torch = old.env(device)
    if device == "cuda":
        require(torch.cuda.is_bf16_supported(), "This CUDA branch requires bfloat16")
    tx, ty, tg, _, y, groups, ctrl = old.training_data(cache, prior)
    weights = train_weights(tx, ty)
    del tx
    x = detail.dataset(cache, source, "train")
    val = detail.dataset(cache, source, "dev")
    old.guard(torch, device)
    build = base.checks(
        dict(
            source=[old.fingerprint()]
            + [
                sha256(Path(f).read_text("utf8").encode()).hexdigest()
                for f in (__file__, detail.__file__, rgb.__file__, rgb.color.__file__)
            ],
            plan=PLAN,
            backend=device,
            torch=str(torch.__version__),
            inputs=[sha256(memoryview(a).cast("B")).hexdigest() for a in (x, ty, weights, val, y)],
        )
    )
    protocol = dict(
        format=old.FORMAT, version=PLAN["version"], plan=PLAN, build=build, parent=base.POLICY
    )
    path = folder / "protocol.json"
    if path.exists():
        require(old.load(path) == protocol, "Mismatched plan or cache")
    else:
        base.save(path, protocol)
    report = dict(
        **protocol,
        backend=device,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        training=old.fold_stats(tg),
        development=old.fold_stats(groups),
        runs=[],
        enabled=False,
        heldoutOpened=False,
        weightedTrainingFrames=int((weights > 1).sum()),
    )
    predictions = {}
    for seed in PLAN["seeds"]:
        member = run(torch, device, seed, folder, x, ty, weights, val, build)
        report["runs"].append(member)
        for e in PLAN["epochs"]:
            file = folder / f"distribution-{seed}-{e}.npy"
            p = np.load(file, allow_pickle=False)
            require(
                sha256(p.tobytes()).hexdigest() == member["epochs"][e - 1]["predictions"], "Stale array"
            )
            key = ("distribution", e)
            predictions[key] = predictions.get(key, 0) + p / len(PLAN["seeds"])
    sweep, selected, dev = old.rank_grid(y, predictions, ctrl, groups)
    if device == "cuda":
        report.update(
            peakAllocatedMiB=round(torch.cuda.max_memory_allocated() / 2**20, 3),
            peakReservedMiB=round(torch.cuda.max_memory_reserved() / 2**20, 3),
        )
    report.update(
        experiments=sweep,
        selected=selected,
        dev=dev,
        epochSeconds=round(sum(r["seconds"] for m in report["runs"] for r in m["epochs"]), 4),
        lastProcessSeconds=round(time.perf_counter() - begin, 4),
    )
    base.save(folder / "development.json", report)
    print("Locked", selected, "epochs seconds", report["epochSeconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "prior", "detail", "folder"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    fit(args.cache, args.prior, args.detail, args.folder, args.device)
