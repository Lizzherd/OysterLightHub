"""Mask-free weights use only a tiny categorical histogram from the client.

Predictions remain observational. The coarse map localizes an object within
the existing RGB grid. It never exposes that object's measured luminance.
"""

import numpy as np
import thor
from thor14_data import CLASSES as OLD_CLASSES
from thor14_evaluate import adjustments, reference, shift
from thor15_data import CLASSES, digest, old, require
from thor15_metrics import CONTROLS
from thor16_data import PLAN, plan, private, verify

DOMAINS = ("portrait", "ade")
FEATURES = [
    "area",
    "concentration",
    "texture",
    "contrast",
    "edge",
    "bright",
    "dark",
    "entropy",
    "tree",
    "building",
]


class Block:
    """Inputs are immutable. Each control runs exactly as in the earlier study."""

    def __init__(self, root, domain, part):
        require(domain in DOMAINS and part in ("train", "development", "audit"), "Unknown partition")
        self.domain, self.part = domain, part
        self.dim = 5 if domain == "portrait" else 4
        verify(root, audit=part == "audit")
        path = private(root) / f"{domain}-{part}.npz"
        self.info = old.load(path.with_suffix(".json"))
        require(
            self.info["digest"] == digest(path) and self.info["support"]["protocol"] == PLAN,
            "Changed measurements",
        )
        with np.load(path, allow_pickle=False) as src:
            self.tokens = src["tokens"]
            self.key = src["key"]
            self.group = src["group"]
            self.labels = src["label"]
            self.y = src["target"]
            self.scene = src["scene"][self.key]
            self.counts = src["votes"]
            self.index = src["index"][self.key]
        n = len(self.key)
        require(
            self.counts.shape == (n, 64)
            and self.y.shape == (n, self.dim)
            and self.tokens.shape[1:] == (64, 18),
            "Local shape mismatch",
        )
        active, conditional, classes, fallback = reference(root)
        data = thor.Dataset(
            [
                (g, k, y, z[:14], z[14:])
                for g, k, y, z in zip(self.group, self.labels, self.y, self.scene, strict=True)
            ],
            classes,
            fallback,
        )
        _, self.base, self.use = thor.infer(data, conditional, active)
        self.z = thor.standard(data.features, active["center"], active["scale"])[:, 1:].astype(
            np.float32
        )
        self.ids = np.array([OLD_CLASSES.index(k) for k in self.labels])
        regular = old.load(old.ASSETS / "thor14-spatial.json")
        self.current = shift(self, adjustments(regular["heads"], self), regular["blend"])
        self.controls = (self.base, self.current, 0.5 * (self.base + self.current))
        require(
            len(self.controls) == len(CONTROLS) and np.isfinite(self.current).all(), "Invalid baseline"
        )
        self.set_counts(self.counts)

    def set_counts(self, value):
        self.counts = value
        self.enabled = self.use & (value.sum(1) >= plan()["input"]["minimumVotes"])
        self.proxy, self.quality = proxies(
            self.tokens[self.key], value, self.current[:, :, 1], self.labels
        )

    def shifted(self, delta, strength):
        estimate = np.clip(
            self.current + delta[:, :, None] * strength, thor.LIMITS[:, 0, None], thor.LIMITS[:, 1, None]
        )
        return np.where(self.enabled[:, None, None], estimate, self.current)


def quantiles(values, votes):
    """Weighted cell order statistics, with deterministic lower tie-breaking."""
    order = np.argsort(values, axis=1, kind="stable")
    sorted_x = np.take_along_axis(values, order, axis=1)
    sorted_w = np.take_along_axis(votes, order, axis=1)
    cumulative = np.cumsum(sorted_w, axis=1)
    index = np.arange(len(values))
    return np.column_stack(
        [
            sorted_x[index, (cumulative * 100 >= cut * cumulative[:, [-1]]).argmax(1)]
            for cut in (5, 50, 95)
        ]
    )


def proxies(grid, votes, medians, labels):
    """Coarse regional contrast and colour proxies, not reference-mask statistics."""
    n = len(labels)
    require(
        grid.shape == (n, 64, 18)
        and votes.shape == (n, 64)
        and np.all((votes >= 0) & (votes <= 36))
        and np.isfinite(grid).all(),
        "Malformed support",
    )
    counts = votes.astype(np.float64)
    total = counts.sum(1, keepdims=True)
    weights = counts / np.maximum(1, total)
    features = np.sum(grid * weights[:, :, None], axis=1)
    low, y, high = quantiles(grid[:, :, 3] * 64.0, counts).T
    rb = quantiles(grid[:, :, 8] * 32.0, counts)[:, 1]
    # The local luma RMS in these tokens was divided by 40 at extraction.
    detail = 40 * features[:, 7]
    highlight = np.hypot(np.maximum(0, high - y), 1.55 * detail)
    shadow = np.hypot(np.maximum(0, y - low), 1.55 * detail)
    proxy = np.column_stack([y, highlight, shadow, rb, medians[:, 4] + y - medians[:, 0]])
    scales = np.asarray(plan()["training"]["scales"])
    residual = np.clip((proxy - medians) / scales, -4, 4)
    residual[total[:, 0] < plan()["input"]["minimumVotes"]] = 0
    entropy = -(weights * np.log(np.clip(weights, 1e-8, 1))).sum(1) / np.log(64.0)
    quality = np.column_stack(
        [
            np.sqrt(total[:, 0] / 2304.0),
            (weights * counts).sum(1) / 36,
            features[:, 17],
            features[:, 7],
            features[:, 2],
            features[:, 5],
            features[:, 6],
            entropy,
            labels == "tree",
            labels == "building",
        ]
    )
    require(
        quality.shape == (n, len(FEATURES)) and np.isfinite(quality).all(), "Bad confidence features"
    )
    return residual.astype(np.float32), quality.astype(np.float32)


def training(blocks):
    cfg = plan()["training"]
    arrays = []
    support = {}
    for block in blocks:
        require(block.part == "train", "Training only")
        use = block.enabled
        n = int(use.sum())
        require(n > 0, "No usable support")
        dim = block.dim
        target = np.zeros((n, 5), np.float32)
        target[:, :dim] = (block.y[use] - block.current[use, :dim, 1]) / np.asarray(cfg["scales"][:dim])
        observed = np.zeros_like(target)
        observed[:, :dim] = 1.0
        weight = old.weight(block.group[use])
        weight = (weight / weight.sum()) * (cfg["publicWeight"] if block.domain == "ade" else 1.0)
        arrays.append(
            (block.proxy[use], block.quality[use], target, observed, weight.astype(np.float32))
        )
        support[block.domain] = dict(
            images=block.info["images"],
            regions=len(use),
            active=n,
            groups=len(set(block.group[use])),
            classActive={k: int((use & (block.labels == k)).sum()) for k in CLASSES},
            support=block.info["support"],
        )
    data = [np.concatenate(v) for v in zip(*arrays, strict=True)]
    data[-1] /= data[-1].mean()
    require(all(v.dtype == np.float32 and np.isfinite(v).all() for v in data), "Invalid training set")
    return data, support


def network(torch, kind):
    nn = torch.nn
    inputs = 2 if kind == "affine" else len(FEATURES)

    class Gate(nn.Module):
        def __init__(self):
            super().__init__()
            self.slope = nn.Linear(inputs, 5)
            self.bias = nn.Linear(inputs, 5)
            nn.init.zeros_(self.slope.bias)
            nn.init.normal_(self.slope.weight, std=0.04)
            nn.init.zeros_(self.bias.bias)
            nn.init.normal_(self.bias.weight, std=0.01)

        def forward(self, proxy, quality):
            z = quality[:, -inputs:]
            return torch.sigmoid(self.slope(z)) * proxy + 0.4 * torch.tanh(self.bias(z))

        def export(self):
            def pair(layer):
                return [layer.weight.detach().cpu().tolist(), layer.bias.detach().cpu().tolist()]

            return dict(
                terms=FEATURES[-inputs:], kind=kind, slope=pair(self.slope), bias=pair(self.bias)
            )

    return Gate()


def predict(weights, proxy, quality):
    n = len(weights["terms"])
    require(n in (2, len(FEATURES)) and weights["terms"] == FEATURES[-n:], "Unexpected variables")

    def affine(k):
        w, b = weights[k]
        return quality[:, -n:] @ np.asarray(w, np.float32).T + np.asarray(b, np.float32)

    result = proxy / (1 + np.exp(-np.clip(affine("slope"), -60, 60))) + 0.4 * np.tanh(affine("bias"))
    require(np.isfinite(result).all(), "Invalid candidate")
    return result


def adjustments_for(block, weights):
    cfg = plan()["training"]
    require(len(weights) == len(cfg["seeds"]), "Incomplete ensemble")
    return np.mean([predict(head, block.proxy, block.quality) for head in weights], axis=0) * np.asarray(
        cfg["scales"]
    )
