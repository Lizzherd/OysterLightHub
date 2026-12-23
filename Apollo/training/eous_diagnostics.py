"""Post-selection development diagnostics for Eous, separate from all gates.

Report changes near semantic boundaries and in object interiors. This file
does not access audit examples, train models, choose parameters or run CUDA.
"""

import argparse
from pathlib import Path

from eous_data import np, read, require, verified_plan, write
from eous_features import positions, samples, sparse
from eous_fit import gate
from eous_metrics import Reference, contour, halo
from eous_views import approved


def bands(truth, first, second, p, q, *, predicted=False):
    ref = Reference(truth, first)
    radius = ref.kernel.shape[0] // 2
    edges = contour(first, np.ones(first.shape, bool)) if predicted else ref.edges
    wide = halo(edges, np.ones((8 * radius + 1,) * 2, np.uint8))
    valid = ref.valid
    boundary = valid & halo(edges, ref.kernel)
    masks = {"adjacent": boundary, "near": valid & wide & ~boundary, "interior": valid & ~wide}
    require(sum(int(mask.sum()) for mask in masks.values()) == ref.size, "Spatial split mismatch")
    old_ok = ref.raw_correct
    new_ok = (second == truth) & valid
    moved = (first != second) & valid
    fixed = moved & new_ok
    broken = moved & old_ok
    brier_diff = (q - new_ok) ** 2 - (p - old_ok) ** 2
    confidence = p >= 0.8
    for name, mask in masks.items():
        yield (
            name,
            dict(
                pixels=int(mask.sum()),
                rawCorrect=int((mask & old_ok).sum()),
                newCorrect=int((mask & new_ok).sum()),
                changed=int((mask & moved).sum()),
                fixed=int((mask & fixed).sum()),
                broken=int((mask & broken).sum()),
                fixedHighConfidence=int((mask & fixed & confidence).sum()),
                brokenHighConfidence=int((mask & broken & confidence).sum()),
                changedNewScore=float(np.sum(q, where=mask & moved, dtype=np.float64)),
                brierDeltaTotal=float(np.sum(brier_diff, where=mask, dtype=np.float64)),
            ),
        )


def describe(job):
    approved(job)
    report = read(job / "eous_validation.json")
    plan = verified_plan(job)
    gate_data = read(job / "selected.json")
    name = report["decision"]["name"]
    bucket = {}
    source = {}
    for _, _, rgb, views, truth in samples(job, "development"):
        loc = positions(views)
        use = loc[gate(gate_data, sparse(rgb, views, loc)) >= gate_data["threshold"]]
        old = views["a"]
        new = old.copy()
        p = views["p"]
        q = p.copy()
        new.flat[use] = views["b"].flat[use]
        q.flat[use] = views["q"].flat[use]
        for predicted, summary in ((False, bucket), (True, source)):
            for key, values in bands(truth, old, new, p, q, predicted=predicted):
                acc = summary.setdefault(key, {})
                for stat, v in values.items():
                    acc[stat] = acc.get(stat, 0) + v
                acc["imagesImproved"] = acc.get("imagesImproved", 0) + int(
                    values["fixed"] > values["broken"]
                )
                acc["imagesWorsened"] = acc.get("imagesWorsened", 0) + int(
                    values["fixed"] < values["broken"]
                )
    for values in [*bucket.values(), *source.values()]:
        n = max(1, values["pixels"])
        values["meanNewScoreOnChanged"] = values.pop("changedNewScore") / max(1, values["changed"])
        values["meanNewCorrectOnChanged"] = values["fixed"] / max(1, values["changed"])
        values["rawAccuracy"] = values["rawCorrect"] / n
        values["newAccuracy"] = values["newCorrect"] / n
        values["brierDelta"] = values.pop("brierDeltaTotal") / n
        require(
            values["fixed"] - values["broken"] == values["newCorrect"] - values["rawCorrect"],
            "Incorrect net gain",
        )
    baseline = report["development"][name]
    for key in ("pixels", "fixed", "broken", "changed"):
        require(
            baseline[key]
            == sum(v[key] for v in bucket.values())
            == sum(v[key] for v in source.values()),
            "Mismatch with original development report",
        )
    require(
        abs(baseline["candidate"]["edgeBandAccuracy"] - bucket["adjacent"]["newAccuracy"]) < 1e-10,
        "Wrong edge band",
    )
    summary = dict(
        source=plan["id"],
        stage="development-after-lock",
        sourceDigest=report["decision"]["candidateDigest"],
        images=baseline["images"],
        candidate=name,
        scope="Per-pixel summaries on development only. Distance to labelled contour in units of r=max(1, round(.003 * min(w,h))). Adjacent <=r, near (r,4r], interior >4r. High confidence refers to original score >=0.8.",
        bands=bucket,
        predictedBands=source,
        predictedScope="Same population as bands but distances are measured relative to edges of the original prediction, without consulting labels for the contour. Accuracy is still measured on valid pixels.",
    )
    write(job / "eous_diagnostics.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(describe(parser.parse_args().job))
