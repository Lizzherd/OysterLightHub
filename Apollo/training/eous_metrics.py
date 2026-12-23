"""Evaluate Eous on complete semantic maps at the source resolution."""

from eous_data import cv, np, require


def contour(labels, valid):
    edges = np.zeros_like(valid)
    for left, right in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
        diff = (labels[left] != labels[right]) & valid[left] & valid[right]
        edges[left] |= diff
        edges[right] |= diff
    return edges


def halo(edges, kernel):
    return cv.dilate(edges.astype(np.uint8), kernel) > 0


def overlap(a, b):
    return int(cv.countNonZero((a & b).view(np.uint8)))


class Reference:
    def __init__(self, truth, original):
        self.valid = truth >= 0
        self.truth = truth
        self.original = original
        self.raw_correct = self.valid & (original == truth)
        self.edges = contour(truth, self.valid)
        self.size = int(self.valid.sum())
        radius = max(1, round(0.003 * min(truth.shape)))
        self.kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
        self.expanded = halo(self.edges, self.kernel)
        self.edge_pixels = int(self.edges.sum())
        self.support = np.bincount(truth[self.valid], minlength=150)
        self.boundary = self.valid & self.expanded

    def evaluate(self, ids, p):
        valid = self.valid
        correct = (ids == self.truth) & valid
        matched = np.bincount(ids[correct], minlength=150)
        union = self.support + np.bincount(ids[valid], minlength=150) - matched
        changed = (ids != self.original) & valid
        fixed = overlap(changed, correct)
        broken = overlap(changed, self.raw_correct)
        person_changes = int(np.count_nonzero((ids == 12) != (self.original == 12)))
        found = contour(ids, valid)
        n = int(found.sum())
        precision = overlap(found, self.expanded) / max(1, n)
        recall = overlap(self.edges, halo(found, self.kernel)) / max(1, self.edge_pixels)
        f1 = 2 * precision * recall / max(1e-12, precision + recall) if n or self.edge_pixels else 1.0
        brier = float(np.sum((p - correct) ** 2, where=valid, dtype=np.float64) / self.size)
        return dict(
            accuracy=matched.sum() / self.size,
            f1=f1,
            brier=brier,
            matched=matched,
            union=union,
            changed=int(changed.sum()),
            fixed=fixed,
            broken=broken,
            person=person_changes,
            edgeHits=overlap(self.boundary, correct),
            edgeCount=int(self.boundary.sum()),
            size=self.size,
            support=self.support,
        )


def mean_iou(rows):
    num = sum(r["matched"] for r in rows)
    denominator = sum(r["union"] for r in rows)
    iou = np.divide(num, denominator, out=np.full(len(num), np.nan), where=denominator > 0)
    return iou, float(np.nanmean(iou))


def intervals(base, rows, plan):
    rng = np.random.default_rng(plan["seed"])
    sample = rng.integers(0, len(rows), (plan["gates"]["bootstrapDraws"], len(rows)))
    results = {}
    for metric in ["accuracy", "f1", "brier"]:
        delta = np.asarray([r[metric] - s[metric] for r, s in zip(rows, base, strict=True)])
        results[metric] = np.percentile(np.mean(delta[sample], axis=1), [2.5, 97.5]).tolist()
    return results


def compare(base, rows, plan, *, audit=False):
    gate = plan["gates"]
    require(len(base) == len(rows) > 0, "Unequal test populations")
    a, m0 = mean_iou(base)
    b, m1 = mean_iou(rows)
    images = sum(r["support"] > 0 for r in base)
    trusted = images >= gate["minimumSupportImages"]
    minimum = float(np.min((b - a)[trusted]))
    raw, new = {}, {}
    delta = {"mIoU": m1 - m0}
    raw["mIoU"], new["mIoU"] = m0, m1
    counts = {}
    for metric in ["accuracy", "f1", "brier"]:
        x, y = [np.array([r[metric] for r in group]) for group in (base, rows)]
        raw[metric] = float(x.mean())
        new[metric] = float(y.mean())
        delta[metric] = new[metric] - raw[metric]
        counts[metric] = {
            "increased": int((y > x).sum()),
            "equal": int((y == x).sum()),
            "decreased": int((y < x).sum()),
        }
    for result, pop in ((raw, base), (new, rows)):
        result["edgeBandAccuracy"] = sum(r["edgeHits"] for r in pop) / max(
            1, sum(r["edgeCount"] for r in pop)
        )
        result["pixelWeightedAccuracy"] = sum(int(r["matched"].sum()) for r in pop) / sum(
            r["size"] for r in pop
        )
    for metric in ("edgeBandAccuracy", "pixelWeightedAccuracy"):
        delta[metric] = new[metric] - raw[metric]
    breaks = sum(r["broken"] for r in rows)
    fixed = sum(r["fixed"] for r in rows)
    person = sum(r["person"] for r in rows)
    precision = fixed / max(1, breaks + fixed)
    checks = dict(
        accuracy=delta["accuracy"] >= gate["minimumMeanAccuracyGain"],
        boundary=delta["f1"] >= gate["minimumContourF1Gain"],
        mIoU=delta["mIoU"] >= gate["minimumMIoUGain"],
        brier=delta["brier"] <= gate["maximumBrierIncrease"],
        precision=precision >= gate["minimumChangePrecision"],
        person=person <= gate["maximumPersonChanges"],
        supportedClass=minimum >= -gate["maximumClassDrop"],
    )
    ci = intervals(base, rows, plan)
    if audit:
        checks["auditCI"] = min(ci["accuracy"][0], ci["f1"][0]) > 0
    worst = int(np.nanargmin(np.where(trusted, b - a, np.nan)))
    return dict(
        images=len(rows),
        pixels=sum(r["size"] for r in rows),
        raw=raw,
        candidate=new,
        gain=delta,
        interval=ci,
        counts=counts,
        changed=sum(r["changed"] for r in rows),
        fixed=fixed,
        broken=breaks,
        netPrecision=precision,
        personChanges=person,
        classesEvaluated=int(np.isfinite(b).sum()),
        guardedClasses=int(trusted.sum()),
        worstGuardedClass=worst,
        worstGuardedDelta=minimum,
        checks=checks,
        passed=all(checks.values()),
    )


def per_class(base, rows):
    from labels import SCENE

    a, _ = mean_iou(base)
    b, _ = mean_iou(rows)
    images = sum(r["support"] > 0 for r in base)
    supported = sum(r["support"] for r in base)

    def box(v):
        return float(v) if np.isfinite(v) else None

    return [
        dict(
            id=k,
            name=SCENE[k],
            pixels=int(supported[k]),
            images=int(images[k]),
            rawIoU=box(a[k]),
            newIoU=box(b[k]),
            change=box(b[k] - a[k]),
        )
        for k in range(150)
    ]
