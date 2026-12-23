"""Fixed descriptive CPU replay of hand-mask coverage and paired errors.

This is a consistency check of existing decisions, never fresh evidence or a
selection phase. No per-image, per-person or session-level predictions leave
the local study. Each view below reuses the exact eligible frames.
"""

import argparse
from pathlib import Path

import numpy as np
import pyrois_occ_hof_fit as hand
from pyrois_occ_hof_fit import core, model

SOURCE = "b9a7ead6bea766f267d497d2772bd261aff204f324a2f68c8148c6872bd0d8b7"
BANDS = (
    ("under0.5", 0, 0.005),
    ("5to10", 0.05, 0.10),
    ("10to20", 0.10, 0.20),
    ("20to40", 0.20, 0.40),
    ("40plus", 0.40, 1.01),
)


def paired(prior, now, group):
    if prior.shape != now.shape or now.shape != group.shape or not len(now):
        raise ValueError("Expected comparable alerts on a populated cohort")
    counts = {
        "priorOnly": int(np.count_nonzero(prior & ~now)),
        "handOnly": int(np.count_nonzero(now & ~prior)),
        "both": int(np.count_nonzero(prior & now)),
        "neither": int(np.count_nonzero(~(prior | now))),
    }
    n = np.unique(group)
    # A descriptive single-volunteer deletion range. This is not an interval estimate.
    values = []
    if len(n) >= 4:
        for person in n:
            keep = group != person
            values.append(float(now[keep].mean() - prior[keep].mean()))
    return {
        "cross": counts,
        "frameRateDifference": float(now.mean() - prior.mean()),
        "leaveOneVolunteerOutMinMax": [min(values), max(values)] if values else None,
    }


def diagnostics(rows, prior, now):
    if (
        len(rows) != len(prior)
        or prior.ndim != 1
        or prior.shape != now.shape
        or prior.dtype != np.bool_
        or now.dtype != np.bool_
    ):
        raise ValueError("Expected aligned boolean decisions")
    y = np.array([r["label"] for r in rows])
    people = np.array([r["person"] for r in rows])
    session = np.array([r["session"] for r in rows])
    pct = np.array([r["fraction"] for r in rows])
    if not np.all(
        ((y == 0) & (pct >= 0) & (pct < 0.005)) | ((y == 1) & (pct >= 0.05) & (pct <= 1))
    ):
        raise ValueError("Ambiguous or changed contact label")
    if set(session.tolist()) - {1, 2}:
        raise ValueError("Unrecognised session")

    def subset(keep):
        size = int(keep.sum())
        active = len(np.unique(people[keep]))
        if active < 3:
            return {"frames": size, "people": active, "suppressed": True}
        return {
            "frames": size,
            "people": active,
            "suppressed": False,
            "prior": hand.rates(prior[keep], people[keep]),
            "hand": hand.rates(now[keep], people[keep]),
        }

    return {
        "sameFrames": {
            k: paired(prior[y == i], now[y == i], people[y == i])
            for i, k in enumerate(("negative", "positive"))
        },
        "coveragePercent": {name: subset((pct >= lo) & (pct < hi)) for name, lo, hi in BANDS},
        "recording": {
            str(j): {
                k: subset((session == j) & (y == i)) for i, k in enumerate(("negative", "positive"))
            }
            for j in (1, 2)
        },
    }


def audit(work, stage):
    if stage not in ("confirm", "extension") or hand.signature()["procedure"] != SOURCE:
        raise ValueError("Wrong frozen readout version")
    final = work / ("hand-audit-" + stage + ".json")
    if final.exists():
        raise ValueError("Already replayed")
    selected, new = hand.locked(work)
    old, baseline = core.sealed(work.parent)
    source = work / ("hand-" + stage + ".json")
    record = core.read(source)
    if (
        record["lock"] != selected
        or record["previous"] != old
        or record["code"] != hand.signature()
    ):
        raise ValueError("Mismatched reference")
    rows, x, info = hand.features(work, stage, core.Backend(False))
    if info["input"] != record["features"]["input"]:
        raise ValueError("Different held cohort")
    after = hand.logits(x, new) >= new["cutoff"]
    prior = model.decision(x, baseline)
    labels = np.array([r["label"] for r in rows])
    people = np.array([r["person"] for r in rows])
    for votes, key in [(after, "handAlert"), (prior, "priorAlert")]:
        if hand.describe(votes, labels, people) != record[key]:
            raise ValueError("CPU replay changed the aggregate")
    out = {
        "version": hand.VERSION,
        "enabled": False,
        "stage": stage,
        "procedure": core.digest(Path(__file__)),
        "confirmation": core.digest(source),
        "lock": selected,
        "device": info["device"]["device"],
        "seconds": info["extractionSeconds"],
        "checkedAggregate": True,
        **diagnostics(rows, prior, after),
        "scope": "Counts by source session and hand mask area within the fixed facial ellipse. No new test cohort. Fewer than three participants suppresses a slice. A leave-one-volunteer-out range is descriptive only.",
    }
    core.write(final, out)
    print(
        stage,
        "confirmed on CPU",
        out["sameFrames"],
        {k: v["frames"] for k, v in out["coveragePercent"].items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("confirm", "extension"))
    opt = parser.parse_args()
    audit(opt.root / "pyrois-lab" / core.DIR / "vlm", opt.stage)
