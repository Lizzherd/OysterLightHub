"""Candidate generation, sparse features and deterministic inference.

Features never receive the reference mask. Native ADE IDs and their confidence
are copied from one of two fixed predictions, without synthesizing a new ID.
"""

from functools import lru_cache

from eous_hd_data import np, plan, read, require

# isort: split
import eous

SPEC = plan()["inputs"]
MAP = np.zeros(256, np.uint8)
for k, group in enumerate(SPEC["classes"], 1):
    MAP[group["ade"]] = k
ALLOWED = MAP > 0
ALLOWED[SPEC["permittedBackground"]] = True
require(not ALLOWED[12], "Person must be protected")
TERMS = (
    eous.TERMS
    + [
        f"{which}_{group}"
        for which in ("base", "other")
        for group in ("background", "building", "sky", "vegetation")
    ]
    + ["referenceProbability", "immediateBase", "immediateOther", "colourFraction"]
)


@lru_cache(maxsize=1)
def palette(job):
    values = np.full(1 << 24, -1, np.int8)
    available = read(job / "classes.json")
    for color in available:
        if color not in SPEC["excludeColors"]:
            values[int(color[1:], 16)] = 0
    for k, group in enumerate(SPEC["classes"], 1):
        require(group["color"] in available, "A2D2 mapping changed")
        values[int(group["color"][1:], 16)] = k
    return values


def reference(job, rgb):
    code = rgb[:, :, 0].astype(np.uint32)
    code = (code << 8) + rgb[:, :, 1]
    code = (code << 8) + rgb[:, :, 2]
    return palette(job)[code]


def eligible(views):
    a, b = views["a"], views["b"]
    return np.flatnonzero(ALLOWED[a] & ALLOWED[b] & (MAP[a] != MAP[b]))


@lru_cache(maxsize=1)
def frozen():
    return eous.load()


def features(rgb, views, rows):
    base = eous.sparse(rgb, views, rows)
    y, x = np.unravel_index(rows, rgb.shape[:2])
    a, b = MAP[views["a"][y, x]], MAP[views["b"][y, x]]
    q = np.eye(4, dtype=np.float32)
    p = eous.gate(frozen(), base)
    ref = rgb[y, x].astype(np.int16)
    s = np.zeros(len(rows), np.float32)
    t = np.zeros_like(s)
    for dy, dx in eous.OFFSETS:
        pos = (np.clip(y + dy, 0, rgb.shape[0] - 1), np.clip(x + dx, 0, rgb.shape[1] - 1))
        dist = np.abs(rgb[pos] - ref).max(1).astype(np.float32)
        wt = 1 / (1 + (dist / 18) ** 2)
        for key in ("a", "b"):
            name = MAP[views[key][pos]]
            s += wt * (name == a)
            t += wt * (name == b)
    matrix = np.column_stack([base, q[a], q[b], p, s / 16, t / 16, (s + 0.1) / (s + t + 0.2)]).astype(
        np.float32
    )
    require(matrix.shape == (len(rows), len(TERMS)) and np.isfinite(matrix).all(), "Bad HD features")
    return matrix


def predict(weights, x, *, terms=TERMS):
    require(weights["terms"] == terms and x.shape[1] == len(terms), "HD feature mismatch")

    def value(k):
        return np.asarray(weights[k], np.float32)

    z = np.clip((x - value("center")) / value("scale"), -6, 6)
    for layer in weights["layers"]:
        z = z @ np.asarray(layer["weight"], np.float32).T + np.asarray(layer["bias"], np.float32)
        if layer["silu"]:
            z = z / (1 + np.exp(-np.clip(z, -60, 60)))
    require(z.shape == (len(x), 1) and np.isfinite(z).all(), "Bad score")
    return 1 / (1 + np.exp(-np.clip(z[:, 0], -60, 60)))


def scores(rgb, views, heads):
    positions = eligible(views)
    result = {k: np.empty(len(positions), np.float32) for k in ["linear100", *heads]}
    for offset in range(0, len(positions), 49152):
        part = slice(offset, offset + 49152)
        x = features(rgb, views, positions[part])
        result["linear100"][part] = x[:, -4]
        for k, weights in heads.items():
            result[k][part] = predict(weights, x)
    return positions, result


def remap(views, take):
    a, p, b, q = (views[key] for key in ("a", "p", "b", "q"))
    old = a.ravel()[take]
    new = b.ravel()[take]
    require(np.all(ALLOWED[old] & ALLOWED[new] & (MAP[old] != MAP[new])), "Forbidden substitution")
    labels, confidence = a.copy(), p.copy()
    labels.flat[take] = new
    confidence.flat[take] = q.ravel()[take]
    require(np.array_equal(labels == 12, a == 12), "Unexpected change to person")
    return labels, confidence
