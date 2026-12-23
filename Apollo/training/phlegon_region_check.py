"""Release aggregates and verify rule application without any local photographs."""

import argparse
import json
import math
import re
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE / "phlegon_region_validation.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(test, message):
    if not test:
        raise ValueError(message)


def close(a, b):
    require(math.isclose(a, b, abs_tol=1.0e-9), "Inconsistent derived value")


def measurements(m):
    raw, pool, p = m["raw"], m["pooled"], m["proposed"]
    for entry in [raw, pool, p]:
        for k in ("brier", "ece", "meanScore", "accuracy"):
            require(0 <= entry[k] <= 1, "Invalid metric")
        for k in ("trusted", "strong"):
            require(0 <= entry[k]["mass"] <= 1, "Invalid mass")
    close(raw["accuracy"], p["accuracy"])
    close(100 * (1 - p["brier"] / raw["brier"]), m["gainVsRaw"])
    close(100 * (1 - p["brier"] / pool["brier"]), m["gainVsPooled"])
    retained = p["trusted"]["mass"] / raw["trusted"]["mass"]
    if "retained" in m:
        close(retained, m["retained"])
    require(("coverage" in m["failed"]) == (retained < 0.74), "Coverage gate mismatch")
    require(m["passed"] == (not m["failed"]), "Decision mismatch")
    return retained


def winner(record):
    passed = []
    for i, candidate in enumerate(record["candidates"]):
        parts = list(candidate["dev"].values())
        ok = all(not item["failed"] and item["passed"] for item in parts)
        require(ok == (candidate["rank"] is not None), "Ineligible rank")
        if ok:
            score = max(1 - item["gainVsPooled"] / 100 for item in parts)
            score += 0.2 * sum(item["proposed"]["ece"] for item in parts) / len(parts)
            close(score, candidate["rank"])
            passed.append((score, i, candidate["version"]))
    require(
        record["selected"] == (min(passed)[-1] if passed else None),
        "Incorrect development winner",
    )


def verify(bundle):
    os_study, transfer, both = [bundle[k] for k in ("v20", "transfer", "v21")]
    require(
        os_study["photos"] == {"train": 689, "dev": 235, "audit": 397},
        "Unexpected split",
    )
    require(os_study["sha"] == transfer["candidateSha"], "Transfer changed the model")
    require(os_study["pooledSha"] == transfer["pooledSha"], "Pooled reference changed")
    require(
        os_study["selected"] == "2.0.0-rc.3" and os_study["audit"]["passed"],
        "Wrong baseline",
    )
    measurements(os_study["audit"])
    require(
        measurements(transfer) < 0.74 and transfer["failed"] == ["coverage"],
        "Check transfer",
    )
    require(sum(transfer["frames"].values()) == 386, "Incomplete MIT reference")
    require(
        sum(both["frames"].values()) - 924 + sum(both["auditFrames"].values()) == 1644,
        "Missing additional MIT data",
    )
    settings = {
        "v21": ("cross", 12),
        "v22": ("bound", 12),
        "v23": ("partial", 18),
        "v24": ("cost", 10),
    }
    for tag, (policy, count) in settings.items():
        d = bundle[tag]
        require(len(d["candidates"]) == count, "Unreported trial")
        require(
            d["populationSha"] == both["populationSha"], "Inconsistent development data"
        )
        require(d["fixedSha"] == os_study["sha"], "Frozen 2.0 reference changed")
        source = HERE / ("phlegon_" + policy + "_plan.json")
        raw = source.read_bytes().replace(b"\r\n", b"\n")
        require(
            sha256(raw).hexdigest() == d["policySha" if tag == "v21" else "boundSha"],
            "Changed policy",
        )
        winner(d)
        if d["selected"]:
            for r in d["chosenDev"].values():
                measurements(r)
                require(r["passed"], "Selected a failing candidate")
        else:
            require(
                d["decision"] == "stop-before-audit" and "audit" not in d, "Audit leak"
            )
    require(both["decision"] == "research-only", "Unconfirmed candidate")
    for m in both["audit"].values():
        require(measurements(m) < 0.74, "Unexpected transfer result")
    for k in ("pooled", "raw", "proposed"):
        close(
            both["balanced"][k], sum(r[k]["brier"] for r in both["audit"].values()) / 2
        )
    require(
        bundle["retrospective"]["selected"] == bundle["v24"]["selected"],
        "Retrospective mismatch",
    )
    for m in bundle["retrospective"]["diagnostics"].values():
        measurements(m)
    require(
        bundle["retrospective"]["diagnostics"]["main"]["failed"] == ["pooled"],
        "Pooled check",
    )
    if bundle["fresh"] is not None:
        require(
            bundle["fresh"]["selected"] == bundle["v24"]["selected"],
            "Independent mismatch",
        )
        measurements(bundle["fresh"]["audit"])
    text = json.dumps(bundle, ensure_ascii=False, allow_nan=False)
    require(
        not re.search(
            r'(?i)\.jpg|\.png|\.npz|https?://|[a-z]:\\\\|"(uid|photo|author|filename|path|geometry|weights)"\s*:',
            text,
        ),
        "Expected aggregate data only",
    )
    return True


def build(root):
    paths = {
        "v20": "fit1/results.json",
        "transfer": "fit1/mit-1500.json",
        "v21": "fit21/results.json",
        "v22": "fit22/lock.json",
        "v23": "fit23/lock.json",
        "v24": "fit24/lock.json",
        "retrospective": "fit24/retrospective.json",
    }
    data = {k: read(root / path) for k, path in paths.items()}
    f = root / "fit24/independent.json"
    data.update(
        fresh=read(f) if f.is_file() else None,
        purpose="Region confidence. No default model changes.",
    )
    verify(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        if not args.root:
            parser.error("--output needs --root")
        data = build(args.root)
        args.output.write_bytes(
            (
                json.dumps(
                    data, allow_nan=False, indent=2, ensure_ascii=False, sort_keys=True
                )
                + "\n"
            ).encode()
        )
    else:
        data = read(REPORT)
        verify(data)
        if args.root:
            require(data == build(args.root), "Aggregate differs from local studies")
    print(
        "Phlegon region audit OK",
        [data[v]["selected"] for v in ("v20", "v21", "v22", "v23", "v24")],
    )
