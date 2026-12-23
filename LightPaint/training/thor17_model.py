"""Two fixed measurements and two small building-only calibration models.

The fit receives five numeric target differences, measured local contrasts,
eight summary features and inverse publisher weights. It never sees reference
masks, filenames, source IDs, owner maps, group names or held-out examples.
"""

from collections import Counter
from dataclasses import dataclass

from thor17_data import PLAN, SPEC, guard, images, np, office, old, require, worker
from thor17_frames import implementation, verify_frame

CFG = SPEC["training"]
NAMES = SPEC["input"]["targetNames"]
SCALE = np.array(SPEC["input"]["scales"], dtype=float)
BOUNDS = np.asarray([[-255, 255], [0, 255], [0, 255], [-510, 510], [-255, 255]])
FEATURES = [
    "buildingArea",
    "interiorFraction",
    "confidence",
    "rimDifference",
    "personArea",
    "fragmentation",
    "saturation",
    "spread",
]


@dataclass
class Inputs:
    previous: np.ndarray
    older: np.ndarray
    direct: np.ndarray
    interior: np.ndarray
    quality: np.ndarray
    active: np.ndarray

    @classmethod
    def create(cls, features):
        n = len(features)
        prior = np.asarray([r["previous"] for r in features], dtype=np.float64)
        parent = np.asarray([r["older"] for r in features], dtype=np.float64)
        require(prior.shape == parent.shape == (n, 5, 3), "Invalid control intervals")
        for x in (prior, parent):
            require(
                np.isfinite(x).all()
                and (np.diff(x, axis=2) >= 0).all()
                and (x >= BOUNDS[:, 0, None]).all()
                and (x <= BOUNDS[:, 1, None]).all(),
                "Invalid baseline values",
            )
        active = np.asarray([r["reason"] == "active" for r in features])
        est = prior[:, :, 1].copy()
        direct, trim = est.copy(), est.copy()
        terms = np.zeros((n, len(FEATURES)))
        for i in np.flatnonzero(active):
            r = features[i]
            require(
                r["actual"]
                and r["eligibleOwner"]
                and r["hasPeople"]
                and r["suggested"] == "1.4.0"
                and len(r["direct"]) == len(r["interior"]) == 5
                and len(r["quality"]) == len(FEATURES),
                "Correction did not reach the application",
            )
            for k, key in (
                ("person", "minPersonSamples"),
                ("building", "minBuildingSamples"),
                ("interior", "minCoreSamples"),
            ):
                require(r["counts"][k] >= SPEC["input"][key], "Missing measurement support")
            direct[i], trim[i], terms[i] = r["direct"], r["interior"], r["quality"]
        require(
            np.isfinite(direct).all()
            and np.isfinite(trim).all()
            and (terms >= 0).all()
            and (terms <= 1).all(),
            "Invalid local summaries",
        )
        # All inactive examples retain the actual parent response in every comparison.
        parent[~active] = prior[~active]
        return cls(prior, parent, direct, trim, terms, active)

    def controls(self):
        return dict(
            previous=self.previous, older=self.older, midpoint=(self.previous + self.older) * 0.5
        )

    def local(self):
        return (self.interior - self.previous[:, :, 1]) / SCALE

    def shift(self, desired):
        require(
            desired.shape == self.direct.shape and np.isfinite(desired).all(), "Invalid desired levels"
        )
        bands = self.previous.copy()
        d = (desired - self.previous[:, :, 1])[self.active, :, None]
        bands[self.active] = np.clip(bands[self.active] + d, BOUNDS[:, 0, None], BOUNDS[:, 1, None])
        return bands


@dataclass
class Cohort:
    features: Inputs
    y: np.ndarray
    groups: np.ndarray
    support: dict

    @classmethod
    def create(cls, records, truth, groups, subset=None):
        require(
            len(records) == len(truth) == len(groups) and len(groups) > 0, "Empty or mismatched cohort"
        )
        idx = np.flatnonzero(subset) if subset is not None else np.arange(len(groups))
        require(len(idx) > 0, "Empty subset")
        rows = [records[i] for i in idx]
        feature = [r["features"] for r in rows]
        group = np.asarray(groups)[idx]
        y = np.asarray(truth, dtype=np.float64)[idx]
        require(y.shape == (len(group), 5) and np.isfinite(y).all(), "Unexpected target")
        inputs = Inputs.create(feature)
        active = inputs.active
        seconds = np.asarray([r["seconds"] for r in rows], dtype=float)
        support = dict(
            images=len(group),
            groups=len(set(group)),
            active=int(active.sum()),
            activeGroups=len(set(group[active])),
            coverage=float(active.mean()),
            trustedPerson=sum(bool(r["hasPeople"]) for r in feature),
            trustedBuilding=sum(bool(r["eligibleOwner"]) for r in feature),
            suggested=sum(bool(r["actual"]) for r in feature),
            conditional=sum(r.get("suggested") == SPEC["control"]["base"] for r in feature),
            reasons=dict(Counter(r["reason"] for r in feature)),
            workerSeconds=np.percentile(seconds, [50, 90]).round(3).tolist(),
            totalWorkerSeconds=round(float(seconds.sum()), 3),
        )
        return cls(inputs, y, group, support)


def cached(root, split, rows):
    version = worker()
    code = implementation()
    folder = office(root) / "frames" / split
    return [verify_frame(folder / (row["digest"] + ".json"), row, version, code) for row in rows]


def historical(root):
    result = {}
    for split, rows in images(root).items():
        reports = cached(root, split, rows)
        result[split] = Cohort.create(
            reports,
            [r["truth"]["building"] for r in rows],
            [r["image"]["author"] for r in rows],
        )
    require(not set(result["train"].groups) & set(result["development"].groups), "Repeated publisher")
    return result


def numeric(block):
    use = block.features.active
    require(int(use.sum()) >= CFG["activeMinimum"], "Insufficient active training observations")
    ids = block.groups[use]
    _, inverse, n = np.unique(ids, return_inverse=True, return_counts=True)
    weights = (1.0 / n[inverse]) / len(n)
    quality = block.features.quality[use]
    avg = weights @ quality
    std = np.maximum(0.025, (weights @ ((quality - avg) ** 2)) ** 0.5)
    x = block.features.local()[use]
    y = (block.y[use] - block.features.previous[use, :, 1]) / SCALE
    return dict(center=avg, scale=std, x=x, y=y, z=quality, w=weights)


def design(mode, z, avg, std):
    require(mode in ("constant", "adaptive"), "Unexpected fitted candidate")
    bias = np.ones((len(z), 1))
    if mode == "constant":
        return bias
    return np.column_stack([bias, np.clip((z - avg) / std, -3, 3)])


def estimate(head, z, x):
    require(head["plan"] == PLAN and head["terms"] == FEATURES, "Model protocol mismatch")
    matrix = design(head["mode"], z, np.asarray(head["center"]), np.asarray(head["scale"]))
    theta = np.asarray(head["theta"])
    require(
        theta.shape == (2, 5, matrix.shape[1]) and np.isfinite(theta).all(), "Unexpected coefficients"
    )
    gain = 1.0 / (1.0 + np.exp(-np.clip(matrix @ theta[0].T, -60, 60)))
    shift = np.tanh(matrix @ theta[1].T) * CFG["maxBias"]
    return gain * x + shift


def predict(inputs, name, head=None):
    require(name in CFG["candidates"], "Unregistered candidate")
    if name == "direct":
        return inputs.shift(inputs.direct)
    if name == "interior":
        return inputs.shift(inputs.interior)
    require(head and head["mode"] == name, "Unverified calibration")
    delta = estimate(head, inputs.quality, inputs.local())
    return inputs.shift(inputs.previous[:, :, 1] + delta * SCALE)


def train(torch, arrays, mode, device):
    """Full batch deterministic fit with each publishing account weighted equally."""
    guard()
    torch.manual_seed(CFG["seed"])
    matrix = design(mode, arrays["z"], arrays["center"], arrays["scale"])
    z, x, y, w = [
        torch.as_tensor(a, dtype=torch.float64, device=device)
        for a in (matrix, arrays["x"], arrays["y"], arrays["w"])
    ]
    init = np.zeros((2, 5, matrix.shape[1]))
    init[0, :, 0] = 0.5
    theta = torch.nn.Parameter(torch.tensor(init, dtype=torch.float64, device=device))
    opt = torch.optim.AdamW([theta], lr=CFG["lr"], weight_decay=CFG["weightDecay"])
    losses = []

    def forward():
        return torch.sigmoid(z @ theta[0].T) * x + CFG["maxBias"] * torch.tanh(z @ theta[1].T)

    for e in range(CFG["epochs"]):
        opt.zero_grad(set_to_none=True)
        err = torch.nn.functional.smooth_l1_loss(forward(), y, reduction="none", beta=CFG["beta"])
        objective = (err.mean(1) * w).sum()
        if matrix.shape[1] > 1:
            objective = objective + CFG["regularization"] * theta[:, :, 1:].square().mean()
        objective.backward()
        opt.step()
        if e in (0, 29, 59, 119, 179):
            losses.append(float(objective.detach().cpu()))
    head = dict(
        plan=PLAN,
        terms=FEATURES,
        mode=mode,
        theta=theta.detach().cpu().tolist(),
        center=arrays["center"].tolist(),
        scale=arrays["scale"].tolist(),
    )
    gap = float(
        np.max(np.abs(estimate(head, arrays["z"], arrays["x"]) - forward().detach().cpu().numpy()))
    )
    require(gap < 1e-8 and np.isfinite(losses).all(), "Inconsistent numerical replay")
    return head, dict(loss=losses, parameters=theta.numel(), numpyGap=gap, digest=old.sha(head))
