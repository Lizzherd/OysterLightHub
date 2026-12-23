"""CUDA-only training of small Pyrois corrections on disjoint, predeclared data."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OYSTER_APOLLO_DEVICE"] = "cuda"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import apollo_compute
import cv2 as cv
import inference
import numpy as np
import pyrois as py
import pyrois_data as data
import torch
from registry import model_path

PLAN = HERE / "pyrois_plan.json"
LOCK = "abfc467e3e41643cb313e21e8c9e780202bb8e59b9c5774b33a0dcdbe2ef8bdf"
CONFIG = data.read(PLAN)
ARGS = CONFIG["adapter"]
RESERVE = 1300
LOOKUP = np.array([255, 0, 1, 1, 2, 2, 3, 5, 4, 6, 255], dtype=np.uint8)
SEED = ARGS["seed"]
_monitor = shutil.which("nvidia-smi")
_last_check = -float("inf")


def stamp():
    return {
        "device": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "onnx": inference.ort.__version__,
        "cv": cv.__version__,
        "numpy": np.__version__,
        "torchAllocatedMiB": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "torchReservedMiB": round(torch.cuda.max_memory_reserved() / 2**20, 2),
        "freeMiB": round(torch.cuda.mem_get_info()[0] / 2**20, 2),
    }


def enforce():
    global _last_check
    if torch.cuda.mem_get_info()[0] < RESERVE * 2**20:
        raise RuntimeError("Reserved desktop GPU memory required; release process and resume later")
    # WDDM can report a per-process virtualization budget through the CUDA API.
    if _monitor and time.monotonic() - _last_check > 6:
        available = subprocess.check_output(
            [_monitor, "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            encoding="ascii",
            timeout=8,
        ).strip()
        _last_check = time.monotonic()
        if int(available) < RESERVE:
            raise RuntimeError("Insufficient dedicated memory for desktop applications")


def setup():
    if data.digest(PLAN.read_bytes().replace(b"\r\n", b"\n")) != LOCK:
        raise ValueError("Protocol changed")
    if (
        ARGS["seed"] != data.SEED
        or py.BASE != data.FACE
        or data.sha(model_path("face")) != py.BASE
        or data.sha(model_path("locator")) != data.LOCATOR
    ):
        raise ValueError("Unexpected base detector or face model")
    if apollo_compute.ACTIVE != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Use the local Apollo CUDA extension for this research")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    cv.setNumThreads(1)
    inference.THREADS = 1
    free, total = torch.cuda.mem_get_info()
    if free < (RESERVE + 900) * 2**20:
        raise RuntimeError("Insufficient GPU memory for Pyrois")
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, min(900 * 2**20, free - RESERVE * 2**20) / total), 0
    )
    print("CUDA ready", stamp(), flush=True)


def located(root, part):
    db = data.read(root / f"located-{part}.json")
    if db["detector"] != data.LOCATOR or db["version"] != data.VERSION or db["source"] != part:
        raise ValueError("Different geometry protocol")
    rows = db["rows"]
    base = data.rows(root, part)
    if [{k: v for k, v in r.items() if k != "det"} for r in rows] != base:
        raise ValueError("Split changed")
    return rows


def patch(rgb, det):
    cx, cy, bw, bh, _ = det
    return inference.crop_square(rgb, cx, cy - 0.035 * bh, 1.68 * max(bh, bw))


def labels_for_fit(label, where, inside, span):
    patch_label = np.full((span, span), 255, np.uint8)
    patch_label[inside] = LOOKUP[label[where]]
    return cv.resize(patch_label, (512, 512), interpolation=cv.INTER_NEAREST_EXACT)


def network():
    engine = inference.Models(adapters=False)
    net = engine.onnx("face")
    if apollo_compute.name(net) != "CUDA":
        raise RuntimeError("CUDA unavailable for the frozen face parser")
    return net


def raw(net, rgb):
    """Use CUDA IO binding, never a fallback to CPU neural inference."""
    x = torch.from_numpy(inference.tensor(rgb, (512, 512))).cuda()
    z = torch.empty((1, 19, 512, 512), device="cuda", dtype=torch.float32)
    io = net.io_binding()
    io.bind_input(net.get_inputs()[0].name, "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
    io.bind_output(net.get_outputs()[0].name, "cuda", 0, np.float32, tuple(z.shape), z.data_ptr())
    torch.cuda.current_stream().synchronize()
    net.run_with_iobinding(io)
    io.synchronize_outputs()
    return z[0]


def train_sample(z, image, target, seed, verify=False):
    flat = z.reshape(19, -1)
    groups = torch.stack(
        [
            flat[1],
            torch.maximum(flat[2], flat[3]),
            torch.maximum(flat[4], flat[5]),
            flat[10],
            flat[11],
            flat[12],
            flat[13],
        ]
    )
    best = groups.amax(0)
    other = flat[list(py.OUTSIDE)].amax(0)
    keep = (
        (best - other > py.DIFFERENCE)
        & (best - flat[6] > py.GLASS_MARGIN)
        & ((groups >= best - py.LIMIT).sum(0) >= 2)
    )
    loc = torch.nonzero(keep, as_tuple=False).reshape(-1)
    selected = loc.cpu().numpy()
    t = target.ravel()[selected]
    available = np.flatnonzero(t != 255)
    if not len(available):
        return None
    if len(available) > ARGS["samplesPerFace"]:
        available = np.random.default_rng(seed).choice(
            available, ARGS["samplesPerFace"], replace=False
        )
    indices = selected[available]
    index = torch.from_numpy(indices).cuda()
    logits = groups[:, index].T
    b = best[index, None]
    rel = torch.cat([logits - b, other[index, None] - b, flat[6, index, None] - b], dim=1)
    features = torch.cat(
        [
            torch.clamp(rel / 4, -3, 0),
            (index[:, None] % 512 + 0.5) / 256 - 1,
            (index[:, None] // 512 + 0.5) / 256 - 1,
        ],
        1,
    )
    aux = py.texture(image).reshape(-1, 7)[indices]
    x = np.concatenate([features.cpu().numpy(), aux], 1)
    scores = logits.cpu().numpy()
    labels = t[available]
    if verify:
        all_locs, all_z, all_x = py.sparse(z.cpu().numpy(), image)
        if (
            not np.array_equal(all_locs, selected)
            or not np.array_equal(all_z[available], scores)
            or not np.array_equal(all_x[available], x)
        ):
            raise ValueError("CUDA and NumPy sparse features diverged")
    return x, scores, labels


def prepare(root, *, supplement=None):
    if supplement is None:
        rows = located(root, "train")
        repository, output, part, protocol = data, root, "train", LOCK
    else:
        part = "renderfit"
        rows = supplement.records(root, part)
        repository, output, protocol = supplement, root / "v11", supplement.LOCK
    dest = output / "samples"
    dest.mkdir(exist_ok=True)
    net = network()
    t0 = time.monotonic()
    jobs = []
    step = 128
    key = data.sha(output / f"located-{part}.json")

    with repository.archive(root, part) as f:
        for start in range(0, len(rows), step):
            path = dest / f"train-{start:05}.npz"
            if not path.exists():
                batch = []
                checks = 0
                for i, item in enumerate(rows[start : start + step], start):
                    if item["det"] is None:
                        continue
                    rgb, label = repository.decode(f, item, part)
                    crop, where, inside = patch(rgb, item["det"])
                    square = cv.resize(crop, (512, 512), interpolation=cv.INTER_LINEAR)
                    y = labels_for_fit(label, where, inside, len(crop))
                    z = raw(net, square)
                    sample = train_sample(z, square, y, SEED + i, verify=checks == 0)
                    if sample is not None:
                        batch.append(sample)
                        checks += 1
                    if i % 16 == 0:
                        enforce()
                if not batch:
                    raise ValueError("Empty training chunk")
                x, score, target = (np.concatenate(seq, 0) for seq in zip(*batch, strict=True))
                tmp = path.with_suffix(".pending")
                with tmp.open("wb") as out:
                    np.savez(
                        out,
                        x=x.astype(np.float32),
                        score=score.astype(np.float32),
                        target=target,
                        faces=len(batch),
                        protocol=protocol,
                        manifest=key,
                    )
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as a:
                if a["protocol"] != protocol or a["manifest"] != key:
                    raise ValueError("Stale feature cache")
                jobs.append(
                    {
                        "name": path.name,
                        "sha256": data.sha(path),
                        "faces": int(a["faces"]),
                        "pixels": len(a["target"]),
                        "classes": np.bincount(a["target"], minlength=7).tolist(),
                    }
                )
            if start % (step * 4) == 0:
                print(
                    "CUDA samples",
                    min(start + step, len(rows)),
                    round(time.monotonic() - t0, 2),
                    stamp(),
                    flush=True,
                )
    report = {
        "part": part,
        "protocol": protocol,
        "manifest": key,
        "images": len(rows),
        "located": sum(r["det"] is not None for r in rows),
        "trained": sum(j["faces"] for j in jobs),
        "pixels": sum(j["pixels"] for j in jobs),
        "classes": np.sum([j["classes"] for j in jobs], 0).tolist(),
        "featuresVerifiedOn": len(jobs),
        "files": jobs,
        "device": stamp(),
        "provider": apollo_compute.name(net),
        "elapsed": round(time.monotonic() - t0, 2),
    }
    data.write(output / "samples.json", report)
    print(
        "Training samples ready", report["trained"], report["pixels"], report["classes"], flush=True
    )


def fit(root):
    manifest = data.read(root / "samples.json")
    if manifest["protocol"] != LOCK or manifest["manifest"] != data.sha(
        root / "located-train.json"
    ):
        raise ValueError("Invalid training samples")
    sizes = manifest["pixels"]
    if sizes < 200000:
        raise ValueError("Small sample")
    # GPU-resident float32 features, labels and frozen logits. No full-image bank.
    x = torch.empty((sizes, py.WIDTH), dtype=torch.float32, device="cuda")
    z = torch.empty((sizes, 7), dtype=torch.float32, device="cuda")
    target = torch.empty(sizes, dtype=torch.long, device="cuda")
    start = 0
    t0 = time.monotonic()
    for record in manifest["files"]:
        path = root / "samples" / record["name"]
        if data.sha(path) != record["sha256"]:
            raise ValueError("Modified training samples")
        end = start + record["pixels"]
        with np.load(path, allow_pickle=False) as f:
            x[start:end].copy_(torch.from_numpy(f["x"]))
            z[start:end].copy_(torch.from_numpy(f["score"]))
            target[start:end].copy_(torch.from_numpy(f["target"]))
        start = end
    # Bound finite-check scratch space to a single chunk inside the CUDA budget.
    if start != sizes or any(
        not torch.isfinite(chunk).all() for tensor in (x, z) for chunk in tensor.split(65536)
    ):
        raise ValueError("Invalid training rows")
    dest = root / "candidates"
    dest.mkdir(exist_ok=True)
    states = []
    for hidden in ARGS["hidden"]:
        torch.manual_seed(SEED)
        nn = torch.nn
        seq = (
            nn.Sequential(nn.Linear(py.WIDTH, hidden), nn.SiLU(), nn.Linear(hidden, 7))
            if hidden
            else nn.Sequential(nn.Linear(py.WIDTH, 7))
        )
        nn.init.zeros_(seq[-1].weight)
        nn.init.zeros_(seq[-1].bias)
        net = seq.cuda().train()
        opt = torch.optim.AdamW(net.parameters(), lr=ARGS["learningRate"], weight_decay=0.005)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ARGS["epochs"], eta_min=0.0003)
        log = []
        lossfn = nn.CrossEntropyLoss()
        for epoch in range(ARGS["epochs"]):
            enforce()
            losses = []
            # Use a CPU permutation to avoid large temporary sorting buffers on CUDA.
            order = torch.randperm(sizes, device="cpu").cuda()
            for idx in order.split(ARGS["batchSize"]):
                opt.zero_grad(set_to_none=True)
                delta = py.SLOPE * torch.tanh(net(x[idx]))
                loss = lossfn(z[idx] + delta, target[idx])
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            del idx, order
            scheduler.step()
            log.append(float(torch.stack(losses).mean()))
            if epoch in (0, ARGS["epochs"] - 1):
                print("Fitting", hidden, epoch + 1, round(log[-1], 6), stamp(), flush=True)
        net.eval()
        weights = {
            "W": net[0].weight.detach().cpu().tolist(),
            "b": net[0].bias.detach().cpu().tolist(),
        }
        if hidden:
            weights.update(
                V=net[-1].weight.detach().cpu().tolist(), c=net[-1].bias.detach().cpu().tolist()
            )
        for fraction in ARGS["fraction"]:
            state = {
                "schema": py.SCHEMA,
                "version": data.VERSION,
                "accepted": False,
                "base": py.BASE,
                "features": list(py.FEATURES),
                "outputs": list(py.NAMES),
                "hidden": hidden,
                "fraction": fraction,
                "weights": weights,
            }
            predict = py.compile_model(state, experimental=True)
            with torch.inference_mode():
                ref = py.SLOPE * fraction * torch.tanh(net(x[:4096]))
                error = float(np.abs(ref.cpu().numpy() - predict(x[:4096].cpu().numpy())).max())
            if error > 1e-4:
                raise ValueError("Exported adapter drift")
            name = f"h{hidden}-{int(fraction * 100)}"
            out = dest / (name + ".json")
            data.write(out, state)
            states.append(
                {
                    "name": name,
                    "sha256": data.sha(out),
                    "hidden": hidden,
                    "fraction": fraction,
                    "maxParityError": error,
                    "loss": log,
                }
            )
    report = {
        "version": data.VERSION,
        "protocol": LOCK,
        "features": data.sha(root / "samples.json"),
        "candidates": states,
        "device": stamp(),
        "seconds": round(time.monotonic() - t0, 2),
    }
    data.write(root / "fit.json", report)
    print("Fit complete", report["seconds"], report["device"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "fit", "validation", "confirm"])
    p.add_argument("lab", type=Path)
    args = p.parse_args()
    setup()
    if args.stage == "prepare":
        prepare(args.lab)
    elif args.stage == "fit":
        fit(args.lab)
    else:
        from pyrois_evaluate import confirm, validation

        (validation if args.stage == "validation" else confirm)(args.lab)


if __name__ == "__main__":
    main()
