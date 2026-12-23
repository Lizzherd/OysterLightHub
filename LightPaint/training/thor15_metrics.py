"""Evaluate new Thor heads against three fixed controls on the actual 1.4 grid."""

from functools import lru_cache

import numpy as np
import thor
from thor14_data import CLASSES as ALL_CLASSES
from thor14_data import TOKENS
from thor14_data import access as previous
from thor14_evaluate import adjustments, reference, shift
from thor15_data import CLASSES, access, digest, old, plan, require

CONTROLS = ("1.3.1", "1.4.0", "midpoint")
DOMAINS = ("portrait", "ade")
PORTRAIT_DIGEST = {
    "train": "92bfe016339627ccb217917aaa18e1fb73559872e6104f8da4616e54066c9036",
    "development": "f15dfe90b69ed1c0ec5b4923ec38e8fc5a4562c113e7b8973041e15afa717c86",
}


@lru_cache(maxsize=1)
def spatial():
    plan()
    return old.load(old.ASSETS / "thor14-spatial.json")


class Block:
    """Raw maps supervise training only. Infer the same fixed references for every domain."""

    def __init__(self, root, domain, part):
        require(domain in DOMAINS and part in ("train", "development", "audit"), "Unknown split")
        access(root / "thor15", part == "audit")
        previous(root / "thor14")
        original = domain == "portrait" and part != "audit"
        folder = root / ("thor14" if original else "thor15")
        self.domain, self.part = domain, part
        self.dim = 5 if domain == "portrait" else 4
        path = folder / f"{domain}-{part}.npz"
        self.info = old.load(path.with_suffix(".json"))
        require(self.info["digest"] == digest(path), "Measurements changed")
        if original:
            require(self.info["digest"] == PORTRAIT_DIGEST[part], "Prior portrait split changed")
        with np.load(path, allow_pickle=False) as data:
            sel = np.isin(data["label"], CLASSES)
            self.key = data["key"][sel]
            self.tokens = data["tokens"]
            self.group = data["group"][sel]
            self.labels = data["label"][sel]
            self.y = data["target"][sel]
            self.scene = data["scene"][self.key]
            self.aux = data["aux"][sel] if part == "train" else None
        require(
            self.y.shape == (len(self.key), self.dim) and self.tokens.shape[1:] == (64, len(TOKENS)),
            "Incorrect shapes",
        )
        active, conditional, classes, fallback = reference(root)
        rows = [
            (g, name, y, s[:14], s[14:])
            for g, name, y, s in zip(self.group, self.labels, self.y, self.scene, strict=True)
        ]
        data = thor.Dataset(rows, classes, fallback)
        _, self.base, self.use = thor.infer(data, conditional, active)
        self.z = thor.standard(data.features, active["center"], active["scale"])[:, 1:].astype(
            np.float32
        )
        self.ids = np.array([ALL_CLASSES.index(k) for k in self.labels])
        self.supported = data.supported
        frozen = spatial()
        self.current = shift(self, adjustments(frozen["heads"], self), frozen["blend"])
        self.controls = (self.base, self.current, (self.base + self.current) / 2)
        require(
            np.isfinite(self.current).all() and self.z.shape == (len(self.key), 34), "Invalid controls"
        )

    def shifted(self, delta, strength):
        require(delta.shape == (len(self.key), 5) and np.isfinite(delta).all(), "Invalid correction")
        result = np.clip(
            self.current + delta[:, :, None] * strength, thor.LIMITS[:, 0, None], thor.LIMITS[:, 1, None]
        )
        return np.where(self.use[:, None, None], result, self.current)


def splits(root, part):
    return [Block(root, d, part) for d in DOMAINS]


def compare(block, estimate, label, *, audit):
    cfg = plan()["decision"]
    take = block.labels == label
    groups = block.group[take]
    unique = len(set(groups))
    sparse = (
        unique < cfg["minimumPortraitGroups" if block.domain == "portrait" else "minimumPublicGroups"]
    )
    default = dict(regions=int(take.sum()), groups=unique, enabled=int(block.use[take].sum()))
    if not len(groups):
        return dict(**default, passed=False, checks={"enoughGroups": False}, minimum=-1e6)

    def measure(x):
        return old.metrics(groups, block.y[take], x[take, : block.dim])

    err, pin, cov = measure(estimate)
    target = err.mean(0)
    scores, checks = {}, dict(enoughGroups=not sparse)
    for name, control in zip(CONTROLS, block.controls, strict=True):
        ref, prior, previous_cov = measure(control)
        gain = old.change(target, ref.mean(0))
        rate = float(gain.mean())
        quantile = float(old.change(pin, prior).mean())
        row = dict(
            meanGain=rate,
            targetGain=gain.tolist(),
            meanPinballGain=quantile,
            referenceMAE=ref.mean(0).tolist(),
            referencePinball=prior.tolist(),
            referenceCoverage=previous_cov.tolist(),
        )
        prefix = "Portrait" if block.domain == "portrait" else "Public"
        checks[name + "Mean"] = rate >= cfg["min" + prefix + "MAEGainPct"]
        checks[name + "Luma"] = float(gain[0]) >= cfg["min" + prefix + "LumaGainPct"]
        checks[name + "Pinball"] = quantile >= cfg["minMeanPinballGainPct"]
        checks[name + "Targets"] = float(gain.min()) >= cfg["minIndividualGainPct"]
        if name == "1.4.0":
            row["paired95"] = old.paired(ref, err)
            row["luma95"] = old.paired(ref[:, :1], err[:, :1])
            if audit:
                checks["paired95"] = row["paired95"][0] > 0
        scores[name] = row
    return dict(
        **default,
        controls=scores,
        MAE=target.tolist(),
        pinball=pin.tolist(),
        coverage=cov.tolist(),
        minimum=min(c["meanGain"] for c in scores.values()),
        checks=checks,
        passed=all(checks.values()),
    )


def decision(blocks, deltas, label, strength):
    rows = {
        b.domain: compare(b, b.shifted(d, strength), label, audit=b.part == "audit")
        for b, d in zip(blocks, deltas, strict=True)
    }
    return dict(
        sets=rows,
        passed=all(row["passed"] for row in rows.values()),
        score=min(row["minimum"] for row in rows.values()),
    )
