"""1.9.1. Local RGB shading and shadow-direction cues, train/dev only.

Use 192 x 96 RGB from odin_probe19_rgb. The two architectures differ in their
access to coarse scene layout. All inference features use one protected crop.
"""

import argparse
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import odin_probe19_fit as old
import odin_probe19_rgb as color
import odin_probe_fit as base

PLAN = dict(
    **{
        k: old.PLAN[k]
        for k in ("reference", "controls", "seeds", "epochs", "trigger", "selection", "split")
    },
    version="1.9.1",
    candidate=["local", "layout"],
    batch=50,
    ordinalMix=list(old.PLAN["ordinalMix"]),
    features="Single 192x96 RGB upper 56%. Centered log-luma, chroma, illumination edges and gradients.",
    target="Signed horizontal contrast. Strong-side, vertical, brightness and same-scene contrast auxiliaries.",
    optimizer=dict(name="AdamW", lr=0.002, decay=0.04, clip=2.0, final=0.0001),
    precision="bfloat16 CUDA convolutions, fp32 losses. No TF32.",
)
require = old.require


def graph(torch, branch):
    F, nn = torch.nn.functional, torch.nn
    require(branch in PLAN["candidate"], "Unknown color architecture")

    def stack(a, b, size=3, stride=1):
        return nn.Sequential(
            nn.Conv2d(a, b, size, stride=stride, padding=size // 2, bias=False),
            nn.BatchNorm2d(b),
            nn.SiLU(),
        )

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Sequential(stack(9, 16, 5, 2), stack(16, 24, 3, 2), stack(24, 24))
            self.mid = nn.Sequential(stack(24, 32, 3, 2), stack(32, 32), nn.Dropout2d(0.08))
            self.last = nn.Sequential(stack(32, 48, 3, 2), stack(48, 48), stack(48, 48, 1))
            self.head = nn.Sequential(
                nn.Linear(104 if branch == "local" else 184, 64),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 6),
            )

        @staticmethod
        def features(rgb):
            cr, cg, cb = rgb.unbind(dim=1)
            level = (0.24 * cr + 0.66 * cg + 0.10 * cb).unsqueeze(1)
            log = torch.log(level + 0.06)
            red = ((cr - cg) / (cr + cg + 0.12)).unsqueeze(1)
            blue = ((cb - cg) / (cb + cg + 0.12)).unsqueeze(1)
            # Cast-shadow boundaries often preserve color more than a
            # material change. Attenuate gradients with strong chroma edges.
            padded = F.pad(torch.cat([log, red, blue], 1), (1, 1, 1, 1), mode="replicate")

            def edge(v):
                amount = (v[:, 1:].abs().sum(1, keepdim=True) * 10 + 1).reciprocal()
                return v[:, :1] * amount

            dx = edge(padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2])
            dy = edge(padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1])
            local = F.avg_pool2d(log, 3, 1, 1, count_include_pad=False)
            base = F.avg_pool2d(log, 9, 1, 4, count_include_pad=False)
            return torch.cat(
                [
                    (level - 0.5) * 3,
                    red * 4,
                    blue * 4,
                    (log - log.mean((2, 3), keepdim=True)) * 2,
                    (log - local) * 8,
                    (local - base) * 6,
                    dx * 4,
                    dy * 4,
                    (dx.abs() + dy.abs()) * 3,
                ],
                dim=1,
            ).clamp(-4, 4)

        def forward(self, rgb):
            x = self.features(rgb).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=rgb.device.type, dtype=torch.bfloat16, enabled=rgb.is_cuda):
                z = self.first(x)
                h = self.mid(z)
                y = self.last(h)
            cues = [item.float().mean((2, 3)) for item in (z, h, y)]
            if branch == "layout":
                for item in (h, y):
                    left, right = item.float().chunk(2, dim=3)
                    cues.append((right - left).mean((2, 3)))
            return self.head(torch.cat(cues, 1))

    return Net().to(memory_format=torch.channels_last)


def objective(torch, net, pixels, target):
    F = torch.nn.functional
    noise = torch.rand((len(pixels), 6), device=pixels.device)
    flip = noise[:, 0] > 0.5
    x = torch.where(flip[:, None, None, None], pixels.flip(-1), pixels)
    gain = (0.9 + 0.2 * noise[:, 1, None] + 0.08 * (noise[:, 2:5] - 0.5))[:, :, None, None]
    x = (x.pow(0.86 + 0.28 * noise[:, 5, None, None, None]) * gain).clamp(0.0, 1.0)
    direction = torch.where(flip, -target[:, 0], target[:, 0])
    category = (direction > -0.1).long() + (direction >= 0.1).long()
    logits = net(x)
    pred = logits[:, 0]
    error = torch.where(flip, -pred, pred) - target[:, 0] / 0.12
    group = error.view(-1, 5)
    diff = group - group.mean(1, keepdim=True)

    def smooth(a, b):
        return F.smooth_l1_loss(a, b, beta=0.4)

    result = smooth(pred, direction / 0.12) + 0.36 * smooth(diff, torch.zeros_like(diff))
    result = result + 0.13 * smooth(logits[:, 1], (target[:, 1] + 0.14) / 0.09)
    result = result + 0.1 * smooth(logits[:, 2], (target[:, 2] - 105.0) / 25.0)
    return result + 0.40 * F.cross_entropy(logits[:, 3:], category, label_smoothing=0.02)


def transfer(torch, x, device):
    return torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 255.0


def predict(torch, net, x, device):
    net.eval()
    results = []
    with torch.inference_mode():
        for i in range(0, len(x), 32):
            image = transfer(torch, x[i : i + 32], device)
            raw = net(torch.cat([image, image.flip(-1)]))
            a, b = raw.chunk(2)
            reg = 0.06 * (a[:, 0] - b[:, 0])
            prob = 0.5 * (a[:, 3:].softmax(1) + b[:, 3:].softmax(1).flip(-1))
            results.append(torch.stack([reg, 0.18 * (prob[:, 2] - prob[:, 0])], 1))
    return torch.cat(results).cpu().numpy().astype(float)


def member(torch, branch, seed, device, folder, x, y, val, build):
    path = folder / f"{branch}-{seed}.pt"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = graph(torch, branch).to(device)
    cfg = PLAN["optimizer"]
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, max(PLAN["epochs"]), eta_min=cfg["final"]
    )
    records, start = [], 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(
            state["build"] == build and state["seed"] == seed and state["branch"] == branch,
            "Bad checkpoint",
        )
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["schedule"])
        rng.bit_generator.state = state["order"]
        torch.set_rng_state(state["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda"])
        records, start = state["records"], state["epoch"]
    for e in range(start + 1, max(PLAN["epochs"]) + 1):
        old.guard(torch, device)
        begin = time.perf_counter()
        net.train()
        ids = old.model.order(rng, len(x) // 25).reshape(-1)
        terms = []
        for i in range(0, len(ids), PLAN["batch"]):
            if i % (PLAN["batch"] * 50) == 0:
                old.guard(torch, device)
            idx = ids[i : i + PLAN["batch"]]
            raw = transfer(torch, x[idx], device)
            labels = base.tensor(torch, y[idx], device)
            opt.zero_grad(set_to_none=True)
            loss = objective(torch, net, raw, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            terms.append(loss.detach())
        scheduler.step()
        value = float(torch.stack(terms).mean())
        require(np.isfinite(value), "Non-finite loss")
        row = dict(epoch=e, loss=round(value, 8))
        if e in PLAN["epochs"]:
            pred = predict(torch, net, val, device)
            name = folder / f"{branch}-{seed}-{e}.npz"
            row["weights"] = base.dump(net, name)
            np.save(name.with_suffix(".npy"), pred, allow_pickle=False)
            row["predictions"] = sha256(pred.tobytes()).hexdigest()
        row["seconds"] = round(time.perf_counter() - begin, 4)
        records.append(row)
        tmp = path.with_suffix(".part")
        torch.save(
            dict(
                model=net.state_dict(),
                opt=opt.state_dict(),
                schedule=scheduler.state_dict(),
                order=rng.bit_generator.state,
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                epoch=e,
                seed=seed,
                branch=branch,
                build=build,
                records=records,
            ),
            tmp,
        )
        tmp.replace(path)
        if e == 1 or e in PLAN["epochs"]:
            print(branch, seed, e, "loss", round(value, 5), "seconds", row["seconds"], flush=True)
    return dict(
        branch=branch, seed=seed, parameters=sum(p.numel() for p in net.parameters()), epochs=records
    )


def fit(cache, prior, rgb, folder, device):
    started = time.perf_counter()
    require(not (folder / "development.json").exists(), "Frozen color result")
    folder.mkdir(parents=True, exist_ok=True)
    torch = old.env(device)
    if device == "cuda":
        require(torch.cuda.is_bf16_supported(), "Requires bfloat16 for CUDA")
    _, ty, tg, _, y, groups, ctrl = old.training_data(cache, prior)
    x = color.dataset(cache, rgb, "train")
    val = color.dataset(cache, rgb, "dev")
    require(len(x) == len(ty) and len(y) == len(val), "Mismatched layouts")
    build = base.checks(
        dict(
            source=[
                old.fingerprint(),
                sha256(Path(__file__).read_text("utf8").encode()).hexdigest(),
                sha256(Path(color.__file__).read_text("utf8").encode()).hexdigest(),
            ],
            plan=PLAN,
            backend=device,
            torch=str(torch.__version__),
            loaded=[sha256(memoryview(a).cast("B")).hexdigest() for a in (x, ty, val, y)],
        )
    )
    protocol = dict(
        format=old.FORMAT, version=PLAN["version"], plan=PLAN, build=build, parent=base.POLICY
    )
    path = folder / "protocol.json"
    if path.exists():
        require(old.load(path) == protocol, "Changed model or images")
    else:
        base.save(path, protocol)
    report = dict(
        **protocol,
        torch=str(torch.__version__),
        backend=device,
        device=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        training=old.fold_stats(tg),
        development=old.fold_stats(groups),
        runs=[],
        enabled=False,
        heldoutOpened=False,
    )
    predictions = {}
    for branch in PLAN["candidate"]:
        for seed in PLAN["seeds"]:
            run = member(torch, branch, seed, device, folder, x, ty, val, build)
            report["runs"].append(run)
            for e in PLAN["epochs"]:
                path = folder / f"{branch}-{seed}-{e}.npy"
                pred = np.load(path, allow_pickle=False)
                require(
                    sha256(pred.tobytes()).hexdigest() == run["epochs"][e - 1]["predictions"],
                    "Prediction mismatch",
                )
                predictions[(branch, e)] = predictions.get((branch, e), 0) + pred / len(PLAN["seeds"])
    # The score and threshold checks are the exact same code as for 1.9.0.
    sweep, choice, dev = old.rank_grid(y, predictions, ctrl, groups)
    report.update(experiments=sweep, selected=choice, dev=dev)
    if device == "cuda":
        report.update(
            peakAllocatedMiB=round(torch.cuda.max_memory_allocated() / 2**20, 3),
            peakReservedMiB=round(torch.cuda.max_memory_reserved() / 2**20, 3),
        )
    report["epochSeconds"] = round(sum(e["seconds"] for r in report["runs"] for e in r["epochs"]), 4)
    report["lastProcessSeconds"] = round(time.perf_counter() - started, 4)
    base.save(folder / "development.json", report)
    print("Locked", choice, "epoch seconds", report["epochSeconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "prior", "rgb", "folder"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = cli.parse_args()
    fit(args.cache, args.prior, args.rgb, args.folder, args.device)
