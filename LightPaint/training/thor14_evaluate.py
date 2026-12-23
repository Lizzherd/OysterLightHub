"""Thor 1.4 development decisions and post-lock audit statistics.

All scores compare with released 1.3.1 on the same observed objects. Keep
fallback rows in place. Never use the auxiliary spatial supervision here.
"""

from functools import lru_cache

import numpy as np
import thor
from thor14_data import CLASSES, TOKENS, access, digest, old, plan, require


@lru_cache(maxsize=1)
def reference(root):
    static, conditional, _ = thor.registry()
    classes, fallback = thor.training_reference(root, static, conditional)
    active = old.load(old.ASSETS / "thor.json")
    return active, conditional, classes, fallback


class Block:
    def __init__(self, root, domain, part):
        job = root / "thor14"
        access(job, part == "audit")
        require(
            domain in {"portrait", "ade"} and part in {"train", "development", "audit"}, "Unknown split"
        )
        self.domain, self.part = domain, part
        self.dim = 5 if domain == "portrait" else 4
        cache = job / f"{domain}-{part}.npz"
        self.info = old.load(cache.with_suffix(".json"))
        require(self.info["digest"] == digest(cache), "Measurements changed")
        with np.load(cache, allow_pickle=False) as z:
            self.tokens = z["tokens"]
            self.key = z["key"]
            self.group = z["group"]
            self.labels = z["label"]
            self.y = z["target"]
            self.scene = z["scene"][self.key]
            self.aux = z["aux"] if part == "train" else None
        require(
            self.y.shape == (len(self.key), self.dim) and self.tokens.shape[1:] == (64, len(TOKENS)),
            "Cache shape mismatch",
        )
        active, conditional, classes, fallback = reference(root)
        rows = [
            (author, label, target, s[:14], s[14:])
            for author, label, target, s in zip(self.group, self.labels, self.y, self.scene, strict=True)
        ]
        data = thor.Dataset(rows, classes, fallback)
        _, self.base, self.use = thor.infer(data, conditional, active)
        self.z = thor.standard(data.features, active["center"], active["scale"])[:, 1:].astype(
            np.float32
        )
        self.ids = np.array(
            [CLASSES.index(name) if name in CLASSES else -1 for name in self.labels], np.int64
        )
        require(
            self.info["supported"] == int((self.ids >= 0).sum()) and np.all(self.ids[self.use] >= 0),
            "Class mismatch",
        )
        require(np.isfinite(self.tokens).all() and np.isfinite(self.z).all(), "Non-finite inputs")
        self.supported = data.supported


def linear(x, pair):
    w, b = pair
    return x @ np.asarray(w, np.float32).T + np.asarray(b, np.float32)


def act(x):
    return x / (1 + np.exp(-np.clip(x, -60, 60)))


def predict(weights, x, z, ids):
    """Reference array implementation of a 64-cell class-conditioned pooling layer."""
    require(np.min(ids) >= 0 and np.max(ids) < len(CLASSES), "Unknown class")
    hidden = act(linear(x, weights["local"]))
    q = np.asarray(weights["query"], np.float32)[ids]
    u = np.sum(hidden * q[:, None, :], axis=2) / np.sqrt(np.float32(hidden.shape[2]))
    soft = np.exp(u - u.max(1, keepdims=True))
    soft /= soft.sum(1, keepdims=True)
    pooled = np.sum(hidden * soft[:, :, None], axis=1)
    mean = np.sum(x * soft[:, :, None], axis=1)
    c = np.eye(len(CLASSES), dtype=np.float32)[ids]
    head = np.concatenate([pooled, mean, z, c], axis=1)
    return linear(act(linear(head, weights["head"])), weights["out"])


def adjustments(weights, block):
    correction = np.zeros((len(block.key), 5))
    rows = np.flatnonzero(block.use)
    for start in range(0, len(rows), 512):
        take = rows[start : start + 512]
        x = block.tokens[block.key[take]]
        stack = [predict(row, x, block.z[take], block.ids[take]) for row in weights]
        correction[take] = np.mean(stack, axis=0)
    require(np.isfinite(correction).all(), "Nonfinite residuals")
    return correction * np.asarray(plan()["training"]["scales"])


def shift(block, delta, blend):
    adjusted = block.base + delta[:, :, None] * blend
    return np.clip(adjusted, thor.LIMITS[:, 0, None], thor.LIMITS[:, 1, None])


def compare(block, result, mask):
    group = block.group[mask]
    dim = block.dim
    rows = [old.metrics(group, block.y[mask], sample[mask, :dim]) for sample in [block.base, result]]
    gains = old.change(rows[1][0].mean(0), rows[0][0].mean(0))
    pin = old.change(rows[1][1], rows[0][1])
    return dict(
        regions=int(mask.sum()),
        groups=len(set(group)),
        supported=int(block.supported[mask].sum()),
        enabled=int(block.use[mask].sum()),
        maeGain=float(gains.mean()),
        targetGain=gains.tolist(),
        quantileGain=float(pin.mean()),
        baseMAE=rows[0][0].mean(0).tolist(),
        mae=rows[1][0].mean(0).tolist(),
        basePinball=rows[0][1].tolist(),
        pinball=rows[1][1].tolist(),
        baseCoverage=rows[0][2].tolist(),
        coverage=rows[1][2].tolist(),
        interval=old.paired(rows[0][0], rows[1][0]),
        lumaInterval=old.paired(rows[0][0][:, :1], rows[1][0][:, :1]),
        improvedGroups=int((rows[1][0][:, 0] < rows[0][0][:, 0]).sum()),
        regressedGroups=int((rows[1][0][:, 0] > rows[0][0][:, 0]).sum()),
    )


def metrics(block, result, detail=False):
    allrows = compare(block, result, np.ones(len(block.key), bool))
    if block.domain == "ade":
        allrows["imageBalanced"] = image_balanced(block, result)
    watch = np.isin(block.labels, thor.WATCH)
    if watch.any():
        allrows["watch"] = compare(block, result, watch)
    if detail:
        groups = {}
        for label in CLASSES:
            mask = block.labels == label
            if not mask.any():
                continue
            y = block.y[mask]
            stats = [
                old.metrics(block.group[mask], y, p[mask, : block.dim])[0].mean(0)
                for p in (block.base, result)
            ]
            gain = old.change(stats[1], stats[0])
            groups[label] = dict(
                regions=int(mask.sum()),
                groups=len(set(block.group[mask])),
                maeGain=float(gain.mean()),
                targetGain=gain.tolist(),
            )
        allrows["classScores"] = groups
    return allrows


def image_balanced(block, result):
    stats = [old.metrics(block.key, block.y, p[:, : block.dim]) for p in (block.base, result)]
    old_mae = stats[0][0].mean(0)
    new_mae = stats[1][0].mean(0)
    gain = old.change(new_mae, old_mae)
    return dict(meanGain=float(gain.mean()), targetGain=gain.tolist(), pictures=len(stats[0][0]))


def assess(people, public, *, audit=False):
    g = plan()["gates"]
    w = people.get("watch", {})
    watch_pass = (audit and w.get("regions", 0) < 30) or w.get("maeGain", -1000.0) >= g[
        "minimumWatchGroupGainPct"
    ]
    return dict(
        portraitMAE=people["maeGain"] >= g["minimumPortraitMAEGainPct"],
        portraitLuma=people["targetGain"][0] >= g["minimumPortraitLumaGainPct"],
        portraitPinball=people["quantileGain"] >= g["minimumPortraitPinballGainPct"],
        portraitTargets=min(people["targetGain"]) >= g["minimumPerTargetGainPct"],
        publicMAE=public["maeGain"] >= g["minimumPublicMAEGainPct"],
        publicLuma=public["targetGain"][0] >= g["minimumPublicLumaGainPct"],
        portraitWatch=bool(watch_pass),
        portraitCoverage=min(people["coverage"]) >= g["minimumCoverage"]
        and max(people["coverage"]) <= g["maximumCoverage"],
        portraitCI=people["interval"][0] > g["minimumPairedLowerPortrait"],
    )


def candidate(people, public):
    return 0.5 * people["maeGain"] + 0.25 * people["targetGain"][0] + 0.25 * public["maeGain"]


def evaluate(blocks, delta, blend, detail=False):
    p, a = [
        metrics(block, shift(block, d, blend), detail) for block, d in zip(blocks, delta, strict=True)
    ]
    checks = assess(p, a, audit=blocks[0].part == "audit")
    info = dict(portrait=p, public=a, checks=checks, score=candidate(p, a), passed=all(checks.values()))
    print(
        "blend",
        blend,
        "MAE",
        round(p["maeGain"], 3),
        "targets",
        np.round(p["targetGain"], 3),
        "CI",
        p["interval"],
        "public",
        round(a["maeGain"], 3),
        "public targets",
        np.round(a["targetGain"], 3),
        "watch",
        round(p.get("watch", {}).get("maeGain", -1000), 3),
        "failed",
        [k for k, v in checks.items() if not v],
        flush=True,
    )
    return info
