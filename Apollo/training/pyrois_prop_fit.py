"""One small research logistic layer on frozen features. GPU preferred."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def fit(x, y, w, device):
    X, Y, W = [torch.as_tensor(t, dtype=torch.float64, device=device) for t in (x, y, w)]
    X = torch.cat((X, torch.ones_like(Y[:, None])), dim=1)
    theta = torch.zeros(X.size(1), dtype=X.dtype, device=device)
    regular = torch.ones_like(theta) * 0.005
    regular[-1] = 1e-7
    loss = []
    for step in range(16):
        if device == "cuda" and torch.cuda.mem_get_info()[0] < 2 * 1024**3:
            raise MemoryError("GPU reserve")
        score = X @ theta
        pred = torch.sigmoid(score)
        loss.append((torch.sum(W * (torch.nn.functional.softplus(score) - Y * score))).item())
        grad = X.T @ (W * (pred - Y)) + regular * theta
        hess = X.T @ (X * (W * pred * (1 - pred))[:, None]) + torch.diag(regular)
        # Solve only a 24x24 system on the CPU; avoid cuSOLVER workspaces.
        change = np.linalg.solve(hess.cpu().numpy(), grad.cpu().numpy())
        theta -= torch.as_tensor(change, dtype=X.dtype, device=device)
        if np.linalg.norm(change) < 1e-9:
            break
    out = theta.cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Invalid fit")
    return out, loss


def available():
    try:
        command = [
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ]
        return int(subprocess.check_output(command, text=True, timeout=8).strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def run(folder):
    if (folder / "freeze-prop.json").exists():
        raise ValueError("Frozen")
    path = folder / "input.npz"
    torch.set_num_threads(2)
    with np.load(path, allow_pickle=False) as inputs:
        x, y, w = inputs["x"], inputs["y"], inputs["w"]
    if len(x) > 100000 or x.shape[1] != 23 or not np.isfinite(x).all():
        raise ValueError("Dimensions")
    device = "cpu"
    memory = 0
    drift = None
    start = time.perf_counter()
    if (
        available() > 4096
        and torch.cuda.is_available()
        and torch.cuda.mem_get_info()[0] > 2400 * 1024**2
    ):
        try:
            weights, loss = fit(x, y, w, "cuda")
            memory = torch.cuda.max_memory_allocated()
            device = "cuda"
        except (MemoryError, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
    duration = time.perf_counter() - start
    t = time.perf_counter()
    cpu, objective = fit(x, y, w, "cpu")
    cpu_time = time.perf_counter() - t
    if device == "cpu":
        weights, loss = cpu, objective
        duration = cpu_time
    else:
        drift = float(np.max(np.abs(weights - cpu)))
        if drift > 1e-6:
            raise ValueError("CPU parity")
        torch.cuda.empty_cache()
    answer = {
        "kernel": device,
        "version": "1.2.0-prop.dev.2",
        "data": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model": "weighted L2 logistic, 23 features and intercept",
        "memoryAllocated": memory,
        "cpuParameterDelta": drift,
        "elapsedSeconds": duration,
        "cpuSeconds": cpu_time,
        "objectiveStart": loss[0],
        "objectiveEnd": loss[-1],
        "iterations": len(loss),
        "coef": weights[:-1].tolist(),
        "intercept": float(weights[-1]),
    }
    (folder / "params.json").write_text(json.dumps(answer, indent=2), encoding="utf8")
    print({k: v for k, v in answer.items() if k not in {"data", "coef", "intercept"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.folder)
