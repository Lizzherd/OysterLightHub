"""Locked 1.9.0 development study. Keep checkpoints and predictions outside the repository.

    python odin_probe19_fit.py CACHE FIT1 FIT19 --device cuda

This command cannot read an audit or official partition. The guard exits with
status 75 after a memory shortage. The same command resumes the saved epoch.
"""

import argparse
import json
import os
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import odin_probe19_model as model
import odin_probe_fit as base
from odin_probe_data import FORMAT, LEVELS, dataset

VERSION = "1.9.0"
PARENT = "27533766410f872ed6b105bef2eb44888ecb9f333902a06294d76889b3ba5b22"
CONTROL = "a508301c3bb62ef66c5bf7dd3c0847f1b2126913ae472849af80a9f0f890847d"
PLAN = dict(
    version=VERSION,
    reference=PARENT,
    controls=CONTROL,
    candidate=["paired", "shading"],
    seeds=[2467, 2803],
    epochs=[4, 8, 14, 20],
    batch=80,
    optimizer=dict(name="AdamW", lr=0.002, decay=0.025, clip=2.0, final=0.00015),
    ordinalMix=[0.0, 0.35],
    trigger="Identical to 1.8. Every evaluation uses its unmodified score and qualifies functions.",
    selection="Average two seeds per architecture. Rank eligible candidates by gain, then share.",
    features="Single upper 56% 96x48 luminance crop. Signed gradients, centered log and bandpass filters.",
    target="Horizontal probe contrast. Vertical and sign-strength auxiliary. Shading uses training siblings only.",
    split=["train", "dev"],
)
HERE = Path(__file__).resolve().parent


def load(file):
    return json.loads(file.read_text("utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def free_ram():
    if os.name == "nt":
        import ctypes

        data = (ctypes.c_uint64 * 8)()
        data[0] = ctypes.sizeof(data)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            raise OSError("Cannot verify system memory")
        return int(data[2])
    return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))


def guard(torch=None, device=None):
    if free_ram() < ((7 if torch is None else 5.5) * 2**30):
        raise SystemExit(75)
    if device == "cuda" and torch.cuda.mem_get_info()[0] < 1400 * 2**20:
        raise SystemExit(75)


def env(device):
    guard()
    torch = base.environment(device)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    guard(torch, device)
    return torch


def fingerprint():
    keys = ["odin_probe_data.py", "odin_probe_fit.py", "odin_probe19_fit.py", "odin_probe19_model.py"]
    return base.checks({k: sha256((HERE / k).read_text("utf8").encode()).hexdigest() for k in keys})


def training_data(cache, old):
    prior = load(old / "development.json")
    require(
        prior["format"] == FORMAT
        and prior["build"] == base.checks(base.POLICY) == PARENT
        and not prior["selected"]
        and prior["controls"] == CONTROL,
        "Expected the unchanged failed 1.8 development study",
    )
    base.split_check(cache, ["train", "dev"])
    tx, ty, tg = dataset(cache, "train")
    x, y, groups = dataset(cache, "dev")
    controls = load(old / "baselines.json")
    fitted = base.baselines(tx, ty)
    require(base.checks(controls) == CONTROL, "Different baselines")
    for key in fitted:
        require(np.allclose(fitted[key], controls[key], rtol=0, atol=1e-9), "Control mismatch")
    ctrl = base.compare(controls, x)
    ref = prior["experiments"][0]["grid"][0]["mae"]
    measured = base.score(y[:, 0], np.zeros(len(y)), ctrl, groups, 0.045)["mae"]
    require(all(abs(measured[k] - ref[k]) < 1e-9 for k in base.CONTROL), "Different development data")
    return tx, ty, tg, x, y, groups, ctrl


def fold_stats(groups):
    return dict(
        scenes=len(groups), frames=len(groups) * LEVELS, buildings=dict(Counter(map(str, groups)))
    )


def train_member(torch, branch, seed, device, folder, train, target, shading, val, build):
    path = folder / f"{branch}-{seed}.pt"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model.graph(torch, branch).to(device)
    config = PLAN["optimizer"]
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"], weight_decay=config["decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(PLAN["epochs"]), eta_min=config["final"])
    records = []
    start = 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(
            saved["build"] == build
            and saved["device"] == device
            and saved["seed"] == seed
            and saved["branch"] == branch,
            "Incompatible resume data",
        )
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["schedule"])
        rng.bit_generator.state = saved["order"]
        torch.set_rng_state(saved["cpu"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["cuda"])
        records, start = saved["records"], saved["epoch"]
    for epoch in range(start + 1, max(PLAN["epochs"]) + 1):
        guard(torch, device)
        begin = time.perf_counter()
        net.train()
        losses = []
        ids = model.order(rng, len(train) // LEVELS).reshape(-1)
        indices = torch.from_numpy(ids).to(device)
        for step, index in enumerate(indices.split(PLAN["batch"])):
            if step % 48 == 0:
                guard(torch, device)
            opt.zero_grad(set_to_none=True)
            loss = model.step(torch, net, train[index], target[index], shading[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config["clip"])
            opt.step()
            losses.append(loss.detach())
        sched.step()
        total = float(torch.stack(losses).mean().item())
        require(np.isfinite(total), "Non-finite objective")
        row = dict(epoch=epoch, loss=round(total, 8))
        if epoch in PLAN["epochs"]:
            pred = model.predict(torch, net, val)
            name = folder / f"{branch}-{seed}-{epoch}.npz"
            row["weights"] = base.dump(net, name)
            np.save(name.with_suffix(".npy"), pred, allow_pickle=False)
            row["predictions"] = sha256(pred.tobytes()).hexdigest()
        row["seconds"] = round(time.perf_counter() - begin, 4)
        records.append(row)
        tmp = path.with_suffix(".part")
        torch.save(
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                schedule=sched.state_dict(),
                order=rng.bit_generator.state,
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                epoch=epoch,
                build=build,
                branch=branch,
                seed=seed,
                device=device,
                records=records,
            ),
            tmp,
        )
        tmp.replace(path)
        if epoch in PLAN["epochs"] or epoch == 1:
            print(branch, seed, epoch, "loss", round(total, 5), "s", row["seconds"], flush=True)
    return dict(
        branch=branch, seed=seed, parameters=sum(v.numel() for v in net.parameters()), epochs=records
    )


def rank_grid(y, predictions, ctrl, groups):
    sweep = []
    best = None
    for (branch, epoch), pred in predictions.items():
        for mix in PLAN["ordinalMix"]:
            p = pred[:, 0] * (1 - mix) + pred[:, 1] * mix
            results = [
                base.score(y[:, 0], p, ctrl, groups, margin) for margin in base.POLICY["confidence"]
            ]
            record = dict(branch=branch, epoch=epoch, ordinalMix=mix, grid=results)
            sweep.append(record)
            for row in results:
                if not base.qualifies(row):
                    continue
                rank = row["gain"], row["sign"]["share"]
                if best is None or rank > best[0]:
                    best = (
                        rank,
                        dict(branch=branch, epoch=epoch, ordinalMix=mix, threshold=row["threshold"]),
                        p,
                    )
    if best is None:
        return sweep, None, None
    _, selected, p = best
    details = base.score(y[:, 0], p, ctrl, groups, selected["threshold"], True)
    return sweep, selected, details


def fit(cache, old, folder, device):
    begin = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    require(not (folder / "development.json").exists(), "Existing result is frozen")
    torch = env(device)
    tx, ty, tg, x, y, groups, ctrl = training_data(cache, old)
    build = base.checks(
        dict(
            source=fingerprint(),
            plan=PLAN,
            backend=device,
            torch=str(torch.__version__),
            loaded=[sha256(a.tobytes()).hexdigest() for a in (tx, ty, tg, x, y, groups)],
        )
    )
    protocol = dict(format=FORMAT, version=VERSION, plan=PLAN, build=build, parent=base.POLICY)
    if (folder / "protocol.json").exists():
        require(load(folder / "protocol.json") == protocol, "Changed training plan")
    else:
        base.save(folder / "protocol.json", protocol)
    train = base.tensor(torch, tx, device)
    targets = base.tensor(torch, ty[:, :2], device)
    val = base.tensor(torch, x, device)
    shade = model.supervision(torch, train)
    report = dict(
        **protocol,
        torch=str(torch.__version__),
        backend=device,
        device=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        training=fold_stats(tg),
        development=fold_stats(groups),
        runs=[],
        enabled=False,
        heldoutOpened=False,
    )
    predictions = {}
    for branch in PLAN["candidate"]:
        for seed in PLAN["seeds"]:
            member = train_member(torch, branch, seed, device, folder, train, targets, shade, val, build)
            report["runs"].append(member)
            for e in PLAN["epochs"]:
                row = member["epochs"][e - 1]
                path = folder / f"{branch}-{seed}-{e}.npy"
                pred = np.load(path, allow_pickle=False)
                require(sha256(pred.tobytes()).hexdigest() == row["predictions"], "Stale predictions")
                predictions[(branch, e)] = predictions.get((branch, e), 0) + pred / len(PLAN["seeds"])
    sweep, selected, metrics = rank_grid(y, predictions, ctrl, groups)
    report.update(experiments=sweep, selected=selected, dev=metrics)
    if device == "cuda":
        report.update(
            peakAllocatedMiB=round(torch.cuda.max_memory_allocated() / 2**20, 3),
            peakReservedMiB=round(torch.cuda.max_memory_reserved() / 2**20, 3),
        )
    report["epochSeconds"] = round(sum(e["seconds"] for r in report["runs"] for e in r["epochs"]), 4)
    report["lastProcessSeconds"] = round(time.perf_counter() - begin, 4)
    base.save(folder / "development.json", report)
    print("Locked", selected, "epoch seconds", report["epochSeconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    fit(args.cache, args.prior, args.folder, args.device)
