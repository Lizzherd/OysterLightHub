"""Post-selection reporting on the single locked Aethon audit pair.

A diagnostic record has no input to choose() or to any acceptance threshold.
"""

import numpy as np
from aethon_v12_metrics import N, per_class, require


def edges(y):
    require(y.ndim == 3, "Expected a stack of label images")
    mask = np.zeros(y.shape, dtype=bool)
    side = y[:, :, 1:] != y[:, :, :-1]
    below = y[:, 1:, :] != y[:, :-1, :]
    mask[:, :, 1:] |= side
    mask[:, :, :-1] |= side
    mask[:, 1:, :] |= below
    mask[:, :-1, :] |= below
    return mask


def softmax_peak(scores):
    # Only the maximum is needed. Subtracting it sets the winning exponent to one.
    return 1.0 / np.exp(scores - scores.max(axis=1, keepdims=True)).sum(axis=1)


def recall(dense, diagnostic):
    """Recover exact hit counts from the already-sealed IoU and precision arrays.

    IoU = TP / (truth + predicted - TP), precision = TP / predicted.
    No additional audit pass over predictions is needed.
    """
    result = []
    for support, iou, p in zip(
        dense["support"], dense["classIoU"], diagnostic["precisionByPrediction"], strict=True
    ):
        if not support:
            result.append(None)
        elif not p or not iou:
            result.append(0.0)
        else:
            hits = support / (1 + 1 / iou - 1 / p)
            require(
                abs(hits - round(hits)) < 1e-6 and 0 <= round(hits) <= support,
                "Inconsistent sealed hit count",
            )
            result.append(round(hits) / support)
    return result


def add_recall(sealed):
    info = sealed["diagnostic"]
    for key, summary in (("baseline", "baseline"), ("candidate", "metrics")):
        info[key]["recallByGroundTruth"] = recall(sealed[summary]["dense"], info[key])
    for i, count in enumerate(sealed["baseline"]["dense"]["support"]):
        if count:
            delta = (
                info["candidate"]["recallByGroundTruth"][i] - info["baseline"]["recallByGroundTruth"][i]
            )
            observed = (
                info["previouslyWrongNowCorrectByGroundTruth"][i]
                - info["previouslyCorrectNowWrongByGroundTruth"][i]
            )
            require(abs(delta * count - observed) < 1e-6, "Inconsistent audit recall")


class Diagnostics:
    def __init__(self, size):
        self.width, self.height = size
        self.calibration = np.zeros((2, 15, 3), dtype=np.float64)
        self.edge = np.zeros((2, 2, N, N), dtype=np.int64)
        self.switch = np.zeros((N, 4), dtype=np.int64)
        self.peak_correct = np.zeros((2, N, 3), dtype=np.float64)
        self.image_deltas = []

    def add(self, labels, before, after):
        truth = labels.ravel()
        require(before.shape == after.shape == (len(truth), N), "Expected matching score tensors")
        border = edges(labels.reshape(-1, self.height, self.width)).ravel()
        old, new = (z.argmax(axis=1) for z in (before, after))
        ok = old == truth
        now = new == truth
        self.switch += np.bincount(
            truth.astype(int) * 4 + ok.astype(int) * 2 + now.astype(int), minlength=N * 4
        ).reshape(N, 4)
        self.image_deltas.extend((now.astype(int) - ok).reshape(labels.shape).mean(axis=1).tolist())
        for k, (score, guess, correct) in enumerate(((before, old, ok), (after, new, now))):
            x = border.astype(int) * N * N + truth.astype(int) * N + guess
            self.edge[k] += np.bincount(x, minlength=2 * N * N).reshape(2, N, N)
            p = softmax_peak(score)
            index = np.minimum(14, np.floor(p * 15).astype(int))
            for column, w in enumerate((None, p, correct)):
                self.calibration[k, :, column] += np.bincount(index, weights=w, minlength=15)
                self.peak_correct[k, :, column] += np.bincount(guess, weights=w, minlength=N)

    def report(self):
        def region(c):
            total = int(c.sum())
            values = per_class(c)
            return {
                "pixels": total,
                "accuracy": float(c.trace() / total) if total else None,
                "foregroundMIoU": float(np.nanmean(values[1:]))
                if np.isfinite(values[1:]).any()
                else None,
            }

        def summary(i):
            count, confidence, hits = self.calibration[i].T
            peak, p_sum, ok = self.peak_correct[i].T
            return {
                "edge": region(self.edge[i, 1]),
                "interior": region(self.edge[i, 0]),
                "topLabelECE15": float(np.abs(confidence - hits).sum() / count.sum()),
                "precisionByPrediction": [
                    float(h / n) if n else None for h, n in zip(ok, peak, strict=True)
                ],
                "confidenceByPrediction": [
                    float(p / n) if n else None for p, n in zip(p_sum, peak, strict=True)
                ],
            }

        delta = np.asarray(self.image_deltas)
        require(len(delta) > 0, "Empty diagnostics")
        return {
            "scope": "Descriptive only. Edge pixels touch another ground-truth label horizontally or vertically on the 128 x 176 grid.",
            "baseline": summary(0),
            "candidate": summary(1),
            "accuracyPerImage": {
                "better": int((delta > 0).sum()),
                "unchanged": int((delta == 0).sum()),
                "worse": int((delta < 0).sum()),
                "medianChange": float(np.median(delta)),
            },
            "previouslyWrongNowCorrectByGroundTruth": self.switch[:, 1].tolist(),
            "previouslyCorrectNowWrongByGroundTruth": self.switch[:, 2].tolist(),
        }
