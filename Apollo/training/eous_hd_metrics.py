"""Compare native outputs on paired frames, resampling sequences not pixels."""

from collections import defaultdict

from eous_hd_model import MAP, np, plan, require
from eous_metrics import contour, halo, overlap


class Frame:
    """Contour matching uses the same 0.3%-of-height tolerance as Eous 1.0."""

    def __init__(self, truth, base, sequence, *, mapping=MAP):
        self.sequence = sequence
        self.base = base
        self.truth = truth
        self.valid = truth >= 0
        self.n = int(self.valid.sum())
        require(self.n > 0, "No valid annotation pixels")
        radius = max(1, round(0.003 * min(truth.shape)))
        self.kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
        self.edges = contour(truth, self.valid)
        self.band = halo(self.edges, self.kernel)
        self.mapping = mapping
        self.original = (self.mapping[base] == truth) & self.valid
        self.size = int(self.edges.sum())
        self.band_n = overlap(self.band, self.valid)

    def evaluate(self, ids, score):
        """Count raw label changes. In cross-domain checks multiple ADE labels may
        collapse to one class. The locked keys fixed and broken therefore mean
        correct-after and correct-before on changed pixels. Both may include the
        same pixel. Their difference remains the exact gain in correct pixels.
        """
        y = self.truth
        a = self.mapping[ids]
        valid = self.valid
        correct = (y == a) & valid
        changed = (ids != self.base) & valid
        person = int(np.count_nonzero((ids == 12) != (self.base == 12)))
        found = contour(a, valid)
        size = int(found.sum())
        precision = overlap(found, self.band) / max(1, size)
        recall = overlap(self.edges, halo(found, self.kernel)) / max(1, self.size)
        f1 = 2 * precision * recall / max(1e-12, precision + recall) if size or self.size else 1.0
        matched = np.asarray([overlap(correct, a == k) for k in (1, 2, 3)])
        union = np.asarray([overlap(valid, (a == k) | (y == k)) for k in (1, 2, 3)])
        return dict(
            sequence=self.sequence,
            matched=matched,
            union=union,
            accuracy=float(correct.sum() / self.n),
            f1=f1,
            edgeAccuracy=overlap(correct, self.band) / max(1, self.band_n),
            discrepancy=float(np.sum((score - correct) ** 2, where=valid, dtype=np.float64) / self.n),
            valid=self.n,
            changed=int(changed.sum()),
            fixed=overlap(correct, changed),
            broken=overlap(self.original, changed),
            person=person,
        )


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sequence"]].append(row)
    labels = sorted(groups)
    columns = ("accuracy", "f1", "edgeAccuracy", "discrepancy", "matched", "union")
    partial = {
        k: np.stack([np.mean([r[k] for r in groups[s]], axis=0) for s in labels]) for k in columns
    }
    return labels, partial


def totals(parts, indices=None):
    def pool(k):
        x = parts[k]
        return x.mean(0) if indices is None else x[indices].mean(1)

    union = pool("union")
    iou = pool("matched") / np.maximum(union, 1.0)
    z = {k: pool(k) for k in ("accuracy", "f1", "edgeAccuracy", "discrepancy")}
    z.update(iou=iou, meanIoU=iou.mean(-1))
    return z


def friendly(values):
    return {k: np.asarray(v).tolist() for k, v in values.items()}


def delta(a, b):
    return {k: a[k] - b[k] for k in a}


def compare(base, rows):
    cfg = plan()
    g = cfg["gates"]
    keys, a = grouped(rows)
    control, b = grouped(base)
    require(
        keys == control and [r["sequence"] for r in rows] == [r["sequence"] for r in base],
        "Nonpaired acquisition sequences",
    )
    reference, proposed = totals(b), totals(a)
    diff = delta(proposed, reference)
    rand = np.random.default_rng(cfg["training"]["seed"])
    sample = rand.integers(0, len(keys), size=(g["bootstrapDraws"], len(keys)))
    gain = delta(totals(a, sample), totals(b, sample))
    interval = {k: np.percentile(x, [2.5, 97.5], axis=0).tolist() for k, x in gain.items()}
    dates = sorted({key[:8] for key in keys})
    days = []
    for day in dates:
        ix = np.array([[i for i, k in enumerate(keys) if k[:8] == day]])
        days.append(
            {k: float(v[0]) for k, v in delta(totals(a, ix), totals(b, ix)).items() if k != "iou"}
        )
    counts = {k: sum(r[k] for r in rows) for k in ("valid", "changed", "fixed", "broken", "person")}
    return dict(
        images=len(rows),
        groups=len(keys),
        dates=len(dates),
        reference=friendly(reference),
        proposed=friendly(proposed),
        delta=friendly(diff),
        interval=interval,
        byDay=days,
        counts=counts,
    )


def decide(report, other, *, audit):
    g = plan()["gates"]
    d = report["delta"]
    tests = dict(
        groups=report["groups"] >= g["minGroupsAudit" if audit else "minGroupsDevelopment"],
        meanIoU=d["meanIoU"] >= g["minMeanIoU"],
        f1=d["f1"] >= g["minF1"],
        accuracy=d["accuracy"] >= g["minAccuracy"],
        perTarget=min(d["iou"]) >= g["minPerTargetIoU"],
        edge=d["edgeAccuracy"] >= g["minEdgeAccuracy"],
        person=report["counts"]["person"] <= g["maxPersonChanges"],
        vsLinearF1=d["f1"] - other["delta"]["f1"] >= g["minF1VsLinear"],
        vsLinearIoU=d["meanIoU"] - other["delta"]["meanIoU"] >= g["minIoUVsLinear"],
    )
    if audit:
        tests.update(
            ciF1=report["interval"]["f1"][0] > g["auditLowerF1"],
            ciIoU=report["interval"]["meanIoU"][0] > g["auditLowerMeanIoU"],
        )
    report.update(checks=tests, passed=all(tests.values()), score=d["f1"] + d["meanIoU"])
    return report
