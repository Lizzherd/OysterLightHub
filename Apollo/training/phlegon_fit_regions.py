"""Fit OpenSurfaces region confidence on training authors and lock dev selection.

Run fit before audit. No per-photo information is saved in an exported
model or report. Each annotated region casts one vote within its image.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phlegon_region import FORMAT, features, logit, score

if __package__:
    from .phlegon_opensurfaces import CROSSWALK
else:
    from phlegon_opensurfaces import CROSSWALK


VERSION = "2.0.0"
RULE = {
    "minTrainingAuthorsForKey": 25,
    "minDevAuthors": 75,
    "minAuditAuthors": 120,
    "minGainVsRaw": 5.0,
    "minGainVsPooled": 1.0,
    "maxECEIncrease": 0.005,
    "minRetainedTrustedMass": 0.74,
    "maxTrustedHitLoss": 0.005,
    "maxCommonKeyBrierRise": 0.028,
    "minKeyAuthors": 35,
    "maxChange": 0.32,
}
# Temperature and bias shared across all classes form the simple alternative.
CONFIGS = (
    ("pooled", 1.0),
    ("class", 2.0),
    ("context", 2.0),
    ("interactions", 3.0),
    ("interactions", 9.0),
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False)
        + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def read(root, required, *, index_path=None):
    # Locate the split via the index. Never inspect audit outcomes during fit.
    known, seen, groups, split = {}, set(), {}, defaultdict(list)
    counts = Counter()
    with (index_path or root / "sources.ndjson").open(encoding="utf8") as f:
        for line in f:
            rec = json.loads(line)
            name, key = rec["split"], str(int(rec["id"]))
            owner = sha256(str(rec["uid"]).encode()).hexdigest()
            if key in known or groups.setdefault(owner, name) != name:
                raise ValueError("Repeated image or shared author")
            known[key] = name, owner
            if name not in required:
                continue
            fp = root / "claims" / (key + ".json")
            if not fp.is_file():
                continue
            data = json.loads(fp.read_text(encoding="utf8"))
            h = data["sourceHash"]
            if data["split"] != name or data["group"] != owner or h in seen:
                raise ValueError("Split or content integrity check failed")
            seen.add(h)
            counts[name] += 1
            for row in data["claims"]:
                if row["key"] not in CROSSWALK.values():
                    continue  # An unmapped class can never match the reference.
                if row["kind"] not in ("scene", "instance") or row.get("conflict"):
                    raise ValueError("Non-viewer claim")
                n, hits = row["n"], row["hits"]
                if not (
                    75 <= n <= row["claim"] <= row["area"]
                    and 0 <= hits <= n
                    and 0.07 <= row["share"] <= 1
                    and 0 <= row["confidence"] <= 1
                ):
                    raise ValueError("Invalid label support")
                split[name].append(dict(row, author=owner, photo=h, truth=hits / n))
    for name in required:
        expected = sum(v[0] == name for v in known.values())
        if counts[name] < 0.95 * expected or not split[name]:
            raise ValueError("Incomplete data for " + name)
    return split, counts


def key_authors(rows):
    out = defaultdict(set)
    for r in rows:
        out[r["key"]].add(r["author"])
    return {k: len(v) for k, v in sorted(out.items())}


def weights(rows):
    """Each author, then photo, then region has equal mass in its parent."""
    photos = defaultdict(set)
    total = Counter()
    for r in rows:
        photos[r["author"]].add(r["photo"])
        total[r["photo"]] += 1
    return np.asarray(
        [
            1.0 / (len(photos) * len(photos[r["author"]]) * total[r["photo"]])
            for r in rows
        ],
        dtype=np.float64,
    )


def fit(rows, mode, ridge, device, version, *, mass=None):
    import torch

    vec = [features(r, mode) for r in rows]
    supported = defaultdict(set)
    for r, ft in zip(rows, vec, strict=True):
        for k in ft:
            supported[k].add(r["author"])
    names = sorted(k for k, a in supported.items() if len(a) >= 10)
    # Penalize rare category and object residuals, never label the raw pixels.
    penalty = [
        0.04 if k in ("bias", "score") else (1.0 if "/" in k else 0.25) for k in names
    ]

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float64)

    mass = weights(rows) if mass is None else np.asarray(mass, dtype=np.float64)
    if (
        mass.shape != (len(rows),)
        or not np.all(np.isfinite(mass))
        or np.min(mass) <= 0
        or abs(1.0 - float(mass.sum())) > 1e-8
    ):
        raise ValueError("Expected finite positive normalized weights")
    w = tensor(mass * len(rows))
    x = tensor([[ft.get(k, 0.0) for k in names] for ft in vec])
    y = tensor([r["truth"] for r in rows])
    offset = tensor([logit(r["confidence"]) for r in rows])
    reg = tensor(penalty) * ridge
    beta = torch.zeros_like(reg)

    # Damped Newton updates for a convex logistic model. A fraction of
    # correct pixels is the binomial target. Support thresholds precede fit.
    def loss(b):
        z = offset + x @ b
        return torch.dot(w, torch.nn.functional.softplus(z) - y * z) + 0.5 * torch.dot(
            reg, b.square()
        )

    for _ in range(32):
        p = (offset + x @ beta).sigmoid()
        g = x.T @ (w * (p - y)) + reg * beta
        h = x.T @ ((w * p * (1 - p)).unsqueeze(1) * x) + torch.diag(reg)
        step = torch.linalg.solve(h, g)
        if float(step.abs().max()) < 1e-9:
            break
        prev = float(loss(beta))
        for t in range(20):
            updated = beta - step / (2**t)
            if float(loss(updated)) <= prev + 1e-10:
                beta = updated
                break
        else:
            raise ValueError("Optimizer stalled")
    if not bool(torch.isfinite(beta).all()):
        raise ValueError("Nonfinite weight")
    model = {
        "format": FORMAT,
        "version": version,
        "keys": sorted(key_authors(rows)),
        "mode": mode,
        "ridge": ridge,
        "maxChange": RULE["maxChange"],
        "weights": {
            k: round(float(v), 9)
            for k, v in zip(names, beta.cpu().tolist(), strict=True)
        },
    }
    expected = (offset + x @ beta).sigmoid().cpu().numpy()
    actual = np.asarray([score(r, model) for r in rows])
    old = np.asarray([r["confidence"] for r in rows])
    if (
        np.max(
            abs(
                actual
                - np.clip(expected, old - model["maxChange"], old + model["maxChange"])
            )
        )
        > 0.000501
    ):
        raise ValueError("Exported scores disagree with fitted weights")
    return model


def metrics(rows, pred):
    y = np.array([r["truth"] for r in rows])
    w = weights(rows)
    p = np.asarray(pred)
    if not np.isfinite(p).all() or np.min(p) < 0 or np.max(p) > 1:
        raise ValueError("Invalid material score")
    reliable = (p >= 0.57) & np.array([r["share"] >= 0.22 for r in rows])
    certain = reliable & (p >= 0.80)

    def quality(mask):
        mass = float(w[mask].sum())
        return {
            "mass": mass,
            "precision": float(w[mask] @ y[mask]) / mass if mass else None,
        }

    return {
        "brier": float(w @ (y * (1 - p) ** 2 + (1 - y) * p**2)),
        "ece": float(
            np.abs(
                np.bincount(np.minimum(14, (p * 15).astype(int)), weights=w * (p - y))
            ).sum()
        ),
        "trusted": quality(reliable),
        "strong": quality(certain),
        "meanScore": float(w @ p),
        "accuracy": float(w @ y),
    }


def basic(rows):
    return {
        "photos": len({r["photo"] for r in rows}),
        "authors": len({r["author"] for r in rows}),
        "claims": len(rows),
        "pixels": sum(r["n"] for r in rows),
    }


def paired(rows, raw, pooled, proposed):
    # The entire paired author vector is resampled in each bootstrap draw.
    ids = np.unique([r["author"] for r in rows], return_inverse=True)[1]
    y = np.asarray([r["truth"] for r in rows])
    w = weights(rows) * (int(ids.max()) + 1)

    def vector(x):
        return np.bincount(ids, weights=w * (x * x + y * (1 - 2 * x)))

    d = np.stack([vector(v) for v in (raw, pooled, proposed)])
    rng = np.random.default_rng(4319)
    v = d[:, rng.integers(0, d.shape[1], size=(2500, d.shape[1]))].mean(2)
    return {
        name: np.quantile(100 * (1.0 - v[2] / v[i]), [0.025, 0.975]).tolist()
        for i, name in enumerate(["gainVsRawCI95", "gainVsPooledCI95"])
    }


def compare(rows, reference, candidate, audit=False):
    raw = np.asarray([r["confidence"] for r in rows])
    pooled = np.asarray([score(r, reference) for r in rows])
    prop = np.asarray([score(r, candidate) for r in rows])
    direct, simple, new = [metrics(rows, a) for a in (raw, pooled, prop)]
    g0 = 100 * (1 - new["brier"] / direct["brier"])
    g1 = 100 * (1 - new["brier"] / simple["brier"])
    counts = basic(rows)
    ok = {
        "authors": counts["authors"]
        >= RULE["minAuditAuthors" if audit else "minDevAuthors"],
        "raw": g0 >= RULE["minGainVsRaw"],
        "pooled": g1 >= RULE["minGainVsPooled"],
        "ece": new["ece"] <= direct["ece"] + RULE["maxECEIncrease"],
        "coverage": new["trusted"]["mass"]
        >= direct["trusted"]["mass"] * RULE["minRetainedTrustedMass"],
        "precision": new["trusted"]["precision"] is not None
        and direct["trusted"]["precision"] is not None
        and new["trusted"]["precision"]
        >= direct["trusted"]["precision"] - RULE["maxTrustedHitLoss"],
    }
    by_group = {}
    for field in ["key", "kind"]:
        for item in sorted({r[field] for r in rows}):
            ix = [i for i, r in enumerate(rows) if r[field] == item]
            sub = [rows[i] for i in ix]
            m0, m1 = [metrics(sub, a[ix]) for a in (raw, prop)]
            values = basic(sub)
            values.update(before=m0["brier"], after=m1["brier"])
            by_group[field + "/" + item] = values
            if values["authors"] >= RULE["minKeyAuthors"]:
                ok[field + "/" + item] = (
                    m1["brier"] - m0["brier"] <= RULE["maxCommonKeyBrierRise"]
                )
    intervals = paired(rows, raw, pooled, prop)
    if audit:
        ok["pairedRaw"] = intervals["gainVsRawCI95"][0] > 0
        ok["pairedPooled"] = intervals["gainVsPooledCI95"][0] > 0
    return dict(
        n=counts,
        raw=direct,
        pooled=simple,
        proposed=new,
        gainVsRaw=g0,
        gainVsPooled=g1,
        **intervals,
        byGroup=by_group,
        failed=[k for k, v in ok.items() if not v],
        passed=all(ok.values()),
    )


def train(root, out, device):
    import torch

    if (out / "locked.json").exists():
        raise ValueError("Do not overwrite a locked trial")
    torch.set_num_threads(2)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA device. Use --device cpu for a separate CPU run."
            )
        torch.cuda.set_per_process_memory_fraction(0.07)
    splits, counts = read(root, ["train", "dev"])
    train_keys = key_authors(splits["train"])
    keys = {k for k, n in train_keys.items() if n >= RULE["minTrainingAuthorsForKey"]}
    data = {k: [r for r in rows if r["key"] in keys] for k, rows in splits.items()}
    if not keys or not data["dev"]:
        raise ValueError("Insufficient material support")
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "version": VERSION,
        "policy": RULE,
        "backend": device,
        "torch": str(torch.__version__),
        "photos": counts,
        "train": basic(data["train"]),
        "support": train_keys,
        "manifestSha": digest(root / "sources.ndjson"),
        "candidates": [],
    }
    options = []
    for idx, (mode, ridge) in enumerate(CONFIGS):
        tag = VERSION + "-rc." + str(idx)
        model = fit(data["train"], mode, ridge, device, tag)
        print(tag, mode, ridge, len(model["weights"]), flush=True)
        if idx == 0:
            reference = model
            dump(out / "pooled.json", model)
            report["pooledSha"] = digest(out / "pooled.json")
            continue
        res = compare(data["dev"], reference, model)
        print("dev", res["gainVsRaw"], res["gainVsPooled"], res["failed"], flush=True)
        report["candidates"].append(
            {
                "version": tag,
                "mode": mode,
                "ridge": ridge,
                "nParameters": len(model["weights"]),
                "dev": res,
            }
        )
        if res["passed"]:
            options.append((res["proposed"]["brier"], idx, model))
    if device == "cuda":
        report["peakMiB"] = round(torch.cuda.max_memory_allocated() / 1048576, 3)
    report["selected"] = None
    if options:
        model = min(options)[2]
        dump(out / "chosen.json", model)
        report.update(selected=model["version"], sha=digest(out / "chosen.json"))
    dump(out / "locked.json", report)


def audit(root, out):
    trial = json.loads((out / "locked.json").read_text("utf8"))
    if not trial["selected"]:
        raise ValueError("Development did not pass. The audit remains unopened.")
    if trial["version"] != VERSION or trial["policy"] != RULE:
        raise ValueError("Protocol does not match selection")
    for f, h in [
        (out / "chosen.json", "sha"),
        (out / "pooled.json", "pooledSha"),
        (root / "sources.ndjson", "manifestSha"),
    ]:
        if digest(f) != trial[h]:
            raise ValueError("Locked file changed")
    # Repeat the pre-fit integrity checks across all splits.
    split, counts = read(root, ["train", "dev", "audit"])
    model = json.loads((out / "chosen.json").read_text("utf8"))
    ref = json.loads((out / "pooled.json").read_text("utf8"))
    existing = {k: v for k, v in counts.items() if k != "audit"}
    if existing != trial["photos"]:
        raise ValueError("Different fitting population")
    rows = [r for r in split["audit"] if r["key"] in model["keys"]]
    trial["photos"]["audit"] = counts["audit"]
    result = compare(rows, ref, model, True)
    trial.update(
        audit=result, decision="transfer-check" if result["passed"] else "research-only"
    )
    dump(out / "results.json", trial)
    print(
        trial["selected"],
        trial["decision"],
        result["n"],
        result["gainVsRaw"],
        result["gainVsPooled"],
        result["failed"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("fit", "audit"))
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.mode == "fit":
        train(a.root, a.out, a.device)
    else:
        audit(a.root, a.out)
