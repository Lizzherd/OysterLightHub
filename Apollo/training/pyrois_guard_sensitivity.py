"""Small annotation-shift and account-deletion checks on the fixed proposal.

Masks remain unchanged. Sample labels moved by one pixel are sensitivity
probes only, with no claim that the moved locations are correctly labelled.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from pyrois_guard_audit import (
    CONTROLS,
    Hands,
    fetch,
    guard,
    np,
    projected_fingers,
    signature,
    src,
    targets,
)

GROUPS = ("allOcclusions", "handOrProp", "cheekControl", "eyeControl")
SHIFTS = {"centre": (0, 0), "left": (-1, 0), "right": (1, 0), "above": (0, -1), "below": (0, 1)}


def rates(mask, hit, hold):
    # Only original facial hits that become holds contribute to the gain.
    y, x = np.nonzero(mask)
    changed = hit & hold
    out = {}
    for name, (dx, dy) in SHIFTS.items():
        u, v = x + dx, y + dy
        valid = (v >= 0) & (v < mask.shape[0]) & (u >= 0) & (u < mask.shape[1])
        if not valid.any():
            raise ValueError("A shifted annotation has no support")
        out[name] = float(np.mean(changed[v[valid], u[valid]]))
    return out


def summarize(rows):
    # Average pictures by publishing account, weighting each account equally.
    means = (
        np.array([[np.mean([r[k] for r in batch]) for k in SHIFTS] for batch in rows.values()])
        * 100
    )
    if len(means) < 2:
        raise ValueError("Need multiple author groups")
    omitted = (means[:, 0].sum() - means[:, 0]) / (len(means) - 1)
    return {
        "authors": len(means),
        "frames": sum(map(len, rows.values())),
        "meanPoints": dict(zip(SHIFTS, means.mean(0).tolist(), strict=True)),
        "oneAccountRemoved": {"min": float(omitted.min()), "max": float(omitted.max())},
    }


def evaluate(root, report, hands):
    result = report["result"]
    mode = report["selection"]
    rows = {k: defaultdict(list) for k in GROUPS}
    if signature(root) != report["signature"]:
        raise ValueError("Guard signature mismatch")
    for ex in src.examples(root, result["part"]):
        view = fetch(ex)
        fingers = projected_fingers(hands.infer(ex["rgb"], ex["det"]), ex["where"])
        code = guard.propose(view, mode=mode, fingers=fingers, experiment=guard.VERSION)
        merged = view["merged"]
        held = code > 0 if code is not None else np.zeros_like(merged, bool)
        for k, m in targets(ex["masks"]).items():
            if k not in rows:
                continue
            hit = (merged == CONTROLS[k]) if k in CONTROLS else (merged >= 1) & (merged <= 7)
            rows[k][ex["author"]].append(rates(m, hit, held))
    checks = {k: summarize(r) for k, r in rows.items()}
    for key, row in checks.items():
        baseline = result["authorResampling"][mode][key]
        if (
            row["authors"] != baseline["authors"]
            or abs(row["meanPoints"]["centre"] - baseline["meanPoints"]) > 1e-8
        ):
            raise ValueError("The centre disagrees with the original audit")
    return checks


def run(root, stage):
    directory = root / "pyrois-lab"
    work = directory / src.DEV
    original = src.data.read(work / "guard-freeze.json")
    frozen = work / "guard-sensitivity-freeze.json"
    main = src.data.read(work / "guard-development.json")
    if (
        src.digest(work / "guard-development.json") != original["development"]
        or signature(root) != original["signature"]
    ):
        raise ValueError("Unexpected original proposal")
    lock = {
        "version": guard.VERSION,
        "mode": original["mode"],
        "protocol": src.LOCK,
        "scriptDigest": src.digest(Path(__file__)),
        "developmentDigest": original["development"],
    }
    models = Hands(directory / "handpose")
    if stage == "freeze":
        if (work / "guard-confirmation.json").exists() or (
            frozen.exists() and src.data.read(frozen) != lock
        ):
            raise ValueError("Too late to freeze")
        evaluate(root, main, models)
        src.data.write(frozen, lock)
        return
    ref = src.data.read(work / "guard-confirmation.json")
    if lock != src.data.read(frozen) or ref["selection"] != main["selection"]:
        raise ValueError("Unmatched supplementary check")
    out = {
        **lock,
        "note": "Author-weighted reduction in coverage, percentage points. Positive for controls means unwanted loss. Translated marks are sensitivity probes, not ground truth. Independent of acceptance gates.",
        "development": evaluate(root, main, models),
        "confirmation": evaluate(root, ref, models),
    }
    src.data.write(work / "guard-sensitivity.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["freeze", "confirm"])
    args = parser.parse_args()
    run(args.root, args.stage)
