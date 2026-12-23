"""Nested building isolation for 1.10.0. Separate CPU and CUDA commands.

For each pair A,B the models see neither building. Both held-out predictions
are cached because the fit is independent of which one is the outer fold.
"""

import argparse
import io
import os
from functools import partial
from itertools import combinations
from pathlib import Path

from loki import HERE, TREE, load, make_model, matrix, np, predict, tree_model
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_fit import check_vram, fit, short, split_data
from loki_fresh_samples import config as component_config
from loki_fresh_samples import dataset
from loki_highlight_support import check_source
from loki_hybrid import expected_bounds

LOCK = "58d40372cbeac17319a680051627543b285e76401247bf1a2d862c6e51d50ac8"
PLAN = HERE / "loki-mix-plan.json"


def config(base):
    data = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(data) == LOCK, "Changed prediction mixing plan")
    log = base / PLAN.name
    if not log.exists():
        log.write_bytes(data)
    require(sha(log.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Mixed study directory")
    plan = read(log)
    require(plan["baselineVersion"] == TREE, "Wrong baseline algorithm")
    return plan


def building_names(d):
    group = sorted(set(map(str, d["building"])))
    require(len(group) == 8, "Expected eight training buildings")
    return group


def pair_indices(d, pair):
    groups = building_names(d)
    require(len(pair) == len(set(pair)) == 2 and set(pair) <= set(groups), "Wrong holdout")
    val = np.isin(d["building"], pair)
    require(not (set(d["scene"][~val]) & set(d["scene"][val])), "View leakage")
    return np.flatnonzero(~val), np.flatnonzero(val)


def output(base, kind, pair):
    require(kind in ("trees", "nets"), "Unknown model")
    token = "-".join(sorted(pair))
    require(token.replace("-", "").isalpha(), "Unknown building")
    return base / "mix" / f"{kind}-{token}.npz"


def check_pair(base, d, kind, pair, path):
    receipt = read(path.with_suffix(".json"))
    train, idx = pair_indices(d, pair)
    require(
        receipt["protocol"] == LOCK
        and receipt["fileSha256"] == digest(path)
        and receipt["samples"] == read(base / "components.json")["samples"]
        and sorted(pair) == receipt["heldOut"]
        and receipt["kind"] == kind
        and receipt["stats"]["checkRows"] == len(idx)
        and receipt["sixBuildingRegions"] == len(train),
        "Nested fold mismatch",
    )
    if kind == "nets":
        require(receipt["stats"]["trainRows"] == len(train), "GPU train rows mismatch")
    with np.load(path, allow_pickle=False) as cache:
        require(np.array_equal(cache["indices"], idx), "Changed row order")
        pred = cache["pred"]
    require(pred.shape == (len(idx), 5, 3) and expected_bounds(pred), "Invalid nested predictions")
    return idx, pred, receipt


def reference(original, pair, val):
    keep = ~np.isin(original["building"], pair)
    src = split_data(original, keep)
    require(
        len(set(src["building"])) == 6 and not set(src["building"]) & set(pair), "Wrong original pool"
    )
    x = short(val["x"])
    params, err = tree_model(src, x)
    use = {"x": x, "old": np.zeros((len(x), 5, 3)), "use": np.ones(len(x), bool)}
    pred = predict(use, make_model(TREE, params))
    return pred, {"trainRows": len(src["x"]), "checkRows": len(x), "maxExportDrift": err}


def available_mib():
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64),
                ("available", ctypes.c_uint64),
                ("rest", ctypes.c_uint64 * 5),
            ]

        state = MemoryStatus()
        state.size = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise ctypes.WinError()
        return state.available // 2**20
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2**20


def resource_guard(start=False, reserve_mib=1440):
    # After admission, the CUDA context and CPU arrays occupy some of the free memory.
    require(reserve_mib >= 1024, "Keep at least one GiB free for other GPU clients")
    if available_mib() < (4813 if start else 3584):
        raise SystemExit("Paused at RAM limit. Resume after memory is available.")
    check_vram(reserve_mib + (411 if start else 0))


def run(base, kind, sets=None, shared_machine=False, reserve_mib=1440):
    guard = (
        partial(resource_guard, reserve_mib=reserve_mib) if shared_machine and kind == "nets" else None
    )
    if guard:
        guard(start=True)
    plan = config(base)
    specs = component_config(base)
    check_source(base)
    d = dataset(base)
    info = read(base / "components.json")
    cfg = next(spec for spec in specs["models"] if spec["version"] == plan["networkVersion"])
    if kind == "trees":
        require(sets is not None, "Pass train-only --sets")
        rows, audit = load(sets, ("train",))
        require(info["audit"] == audit, "Different pooled rows")
        full = matrix(rows["train"], {})
        original = {k: full[k] for k in ("x", "y", "building", "use")}
        require(building_names(original) == building_names(d), "Wrong building set")
    (base / "mix").mkdir(exist_ok=True)
    groups = building_names(d)
    for k, pair in enumerate(combinations(groups, 2), start=1):
        path = output(base, kind, pair)
        if path.exists() and path.with_suffix(".json").exists():
            check_pair(base, d, kind, pair, path)
            continue
        train, idx = pair_indices(d, pair)
        val = split_data(d, idx)
        if kind == "trees":
            pred, stats = reference(original, pair, val)
        else:
            pred, _, stats = fit(split_data(d, train), val, cfg, resource_guard=guard)
        require(expected_bounds(pred) and pred.shape == (len(idx), 5, 3), "Invalid nested fold")
        # The checksum is computed before writing the completion marker.
        buffer = io.BytesIO()
        np.savez(buffer, indices=idx, pred=pred)
        temporary = path.with_suffix(".part")
        temporary.write_bytes(buffer.getbuffer())
        temporary.replace(path)
        meta = {
            "protocol": LOCK,
            "kind": kind,
            "samples": info["samples"],
            "heldOut": list(pair),
            "sixBuildingRegions": len(train),
            "stats": stats,
            "fileSha256": digest(path),
        }
        write(path.with_suffix(".json"), meta)
        check_pair(base, d, kind, pair, path)
        print(f"{kind}: {k}/28", pair, stats, flush=True)


def inner_predictions(base, d, outer):
    """Return aligned predictions for the seven covered inner buildings only."""
    buildings = building_names(d)
    require(outer in buildings, "Wrong outer holdout")
    keep = np.flatnonzero(d["building"] != outer)
    out = []
    headers = []
    for kind in ("trees", "nets"):
        pred = np.full((len(d["x"]), 5, 3), np.nan)
        for inner in buildings:
            if outer == inner:
                continue
            pair = (outer, inner)
            idx, value, meta = check_pair(base, d, kind, pair, output(base, kind, pair))
            mask = d["building"][idx] == inner
            assign = idx[mask]
            require(len(assign) > 0 and np.isnan(pred[assign]).all(), "Duplicate or empty inner fold")
            pred[assign] = value[mask]
            headers.append(meta)
        require(
            np.isnan(pred[d["building"] == outer]).all() and expected_bounds(pred[keep]), "Nested leakage"
        )
        out.append(pred[keep])
    return keep, *out, headers


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["trees", "nets"])
    p.add_argument("base", type=Path)
    p.add_argument("--sets", type=Path)
    p.add_argument(
        "--reserve-mib",
        type=int,
        default=1440,
        help="Free VRAM to retain during each shared GPU run, in MiB.",
    )
    p.add_argument(
        "--shared-machine",
        action="store_true",
        help="Keep a larger memory reserve while other applications use the same GPU.",
    )
    args = p.parse_args()
    run(args.base, args.kind, args.sets, args.shared_machine, args.reserve_mib)
