"""Verify the public aggregate or rebuild it from an existing private experiment.

    python thor17_review.py
    python thor17_review.py --study ROOT
    python thor17_review.py --study ROOT --export

The first form needs only Python. It checks support, metric identities, gates and
the decision. It cannot regenerate bootstrap samples without the local records.
The second recomputes all development statistics from the sealed fit and cached
application outputs. It never loads an independent mask or reopens an audit.
"""

import argparse
import json
import math
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "thor17_validation.json"
PLAN = "5235f7d44bce75a9855a8bba605884df411cd6ebd29d8e68b630d698d4f2a1d4"
TRANSFER = "226bf5f1934d28a2c63b81b24b74529e927e29a9fd057ae4537056690e7ea865"
ALLOWED_REASONS = {
    "active",
    "noTrustedPerson",
    "buildingAbsent",
    "buildingReview",
    "notInAdvice",
    "baselineFallback",
    "smallView",
    "smallBuilding",
    "smallPerson",
    "littleInterior",
}


def read(path):
    return json.loads(path.read_text("utf8"))


def digest(data):
    return sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def must(ok, message):
    if not ok:
        raise ValueError(message)


def finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def valid_hash(text):
    return isinstance(text, str) and re.fullmatch("[a-f0-9]{64}", text) is not None


def histogram(d):
    must(isinstance(d, dict) and all(type(x) is int and x >= 0 for x in d.values()), "Invalid counts")
    return sum(d.values())


def public_fields(report):
    """Reject unplanned strings, raw measurements and per-image payloads at export."""
    names = """
        version enabled transferPlan diagnostic panel supplement development audit plan worker
        parity maxDelta compared auditPanel
        implementation population membership training fitted compute candidates selected planned
        eligible excluded largerPerson checked licenses exact dhash orientation missing corrupt
        portraitImages authorGroups works excludedADE excludedOI priorBenchmarks extension
        additionalLedger trainingADE images groups active activeGroups coverage trustedPerson
        trustedBuilding suggested conditional reasons workerSeconds totalWorkerSeconds constant
        adaptive loss parameters numpyGap digest trainer device processor seconds allocatedMiB
        reservedMiB direct interior skipped passed summary controls checks mae pinball bandCoverage
        previous older midpoint reference targetGain meanGain pinballGain paired95 luma95 lumaCases
        better worse tied positiveLower frames unstable main score support train threads cpu aethon
        sources mys dy xhs labels credited authors urban usedForSelection splits activeDevelopment
        priorAuthors remainingAuthors remainingUrban photosDownloaded
        underFive atLeastFive luma area byStatus small medium large inactive fraction
        medianBuilding unowned person building wall sky vegetation opening ground other 1 2 3 4 5
    """
    allowed = set(names.split()) | ALLOWED_REASONS
    allowed.update(
        k + suffix
        for k in ("previous", "older", "midpoint")
        for suffix in ("Mean", "Luma", "Individual", "Pinball")
    )

    def check(value, key=None):
        if isinstance(value, dict):
            must(not (set(value) - allowed), "Unexpected report field")
            for name, item in value.items():
                check(item, name)
        elif isinstance(value, list):
            must(
                len(value) <= 5 and all(finite(x) for x in value),
                "Only short numeric vectors may be exported",
            )
        elif isinstance(value, str):
            ok = (
                key == "version"
                and value == "Yggdrasil/Thor/1.7.0-building"
                or key == "selected"
                and value in ("direct", "interior", "constant", "adaptive")
                or key == "device"
                and value in ("cuda", "cpu")
                or key == "skipped"
                and value == "insufficient-active-training"
                or key == "trainer"
                and re.fullmatch(r"[0-9.]+(?:\+(?:cu[0-9]+|cpu))?", value)
                or key == "processor"
                and re.fullmatch(r"CPU|NVIDIA [A-Za-z0-9 .-]{2,54}", value)
                or key
                in {
                    "plan",
                    "worker",
                    "transferPlan",
                    "implementation",
                    "population",
                    "digest",
                    "development",
                }
                and valid_hash(value)
            )
            must(ok, "Unexpected report text")
        else:
            must(value is None or isinstance(value, bool) or finite(value), "Non-numeric report value")

    check(report)


def support(s, expect=None):
    n, g, m, a = (s[key] for key in ("images", "groups", "active", "activeGroups"))
    integers = [n, g, m, a, s["trustedPerson"], s["trustedBuilding"], s["suggested"], s["conditional"]]
    must(all(type(i) is int and 0 <= i <= n for i in integers) and n >= g > 0, "Invalid sample counts")
    must(a <= min(m, g) and (a == 0) == (m == 0) and g - a <= n - m, "Invalid active groups")
    must(
        m <= min(integers[4:]) and s["conditional"] <= s["suggested"] and s["coverage"] == m / n,
        "Invalid eligibility",
    )
    reasons = s["reasons"]
    must(
        histogram(reasons) == n
        and reasons.get("active", 0) == m
        and set(reasons) <= ALLOWED_REASONS
        and reasons.get("noTrustedPerson", 0) == n - s["trustedPerson"],
        "Invalid fallback accounting",
    )
    p = s["workerSeconds"]
    must(len(p) == 2 and 0 < p[0] <= p[1] <= s["totalWorkerSeconds"], "Invalid worker time")
    if expect:
        must((n, g) == (expect["images"], expect["publishers"]), "Population changed")


def meters(stats):
    for key in ("mae", "pinball", "bandCoverage"):
        v = stats[key]
        must(len(v) == 5 and all(finite(x) and x >= 0 for x in v), "Invalid metrics")
    must(max(stats["bandCoverage"]) <= 1, "Invalid interval coverage")


def gain(x, y):
    return [(b - a) / max(1e-8, b) for a, b in zip(x, y, strict=True)]


def evaluation(row, s, plan, split):
    primary = None
    metrics = row["summary"]
    meters(metrics)
    thresholds = plan["evaluation"]
    mincount = thresholds[split]
    checks = dict(
        groups=s["groups"] >= mincount["minGroups"],
        activeGroups=s["activeGroups"] >= mincount["minActiveGroups"],
        coverage=s["coverage"] >= mincount["minCoverage"],
    )
    must(list(row["controls"]) == plan["training"]["controls"], "Missing control")
    for key, item in row["controls"].items():
        ref = item["reference"]
        meters(ref)
        values = gain(metrics["mae"], ref["mae"])
        pin = sum(gain(metrics["pinball"], ref["pinball"])) / 5
        avg = sum(values) / 5
        must(
            values == item["targetGain"]
            and abs(pin - item["pinballGain"]) < 1e-13
            and abs(avg - item["meanGain"]) < 1e-13,
            "Gain arithmetic changed",
        )
        main = key == "previous"
        gate = thresholds["primary" if main else "secondary"]
        checks[key + "Mean"] = avg >= gate["minMeanGain"]
        checks[key + "Luma"] = values[0] >= gate["minLumaGain"]
        checks[key + "Individual"] = min(values) >= -gate["maxRegression"]
        checks[key + "Pinball"] = pin >= -gate["maxPinballIncrease"]
        if main:
            for name in ("paired95", "luma95"):
                lo, hi = item[name]
                must(finite(lo) and finite(hi) and lo <= hi <= 1, "Invalid paired interval")
            checks["positiveLower"] = item["paired95"][0] > 0
            cases = item["lumaCases"]
            must(
                set(cases) == {"better", "worse", "tied"}
                and histogram(cases) == s["images"]
                and cases["tied"] >= s["images"] - s["active"],
                "Unexplained changed frames",
            )
            primary = avg
    must(row["checks"] == checks and row["passed"] is all(checks.values()), "Invalid qualification")
    return primary


def development(d, plan):
    must(
        d["plan"] == PLAN
        and d["worker"] == plan["control"]["worker"]
        and d["enabled"] is False
        and valid_hash(d["implementation"])
        and valid_hash(d["population"]),
        "Unexpected model version",
    )
    s = d["membership"]
    must(
        s["planned"] == plan["population"]["independent"]["count"]
        and s["planned"] - histogram(s["excluded"]) == s["eligible"] == histogram(s["licenses"])
        and set(s["licenses"]) <= {"4", "5"}
        and 0 <= s["largerPerson"] <= s["eligible"],
        "COCO eligibility changed",
    )
    support(d["training"], plan["population"]["train"])
    support(d["development"], plan["population"]["development"])
    cfg = plan["training"]
    learned = d["training"]["active"] >= cfg["activeMinimum"]
    must(
        set(d["fitted"]) == ({"constant", "adaptive"} if learned else set())
        and (d["compute"] is not None) == learned,
        "Training gate mismatch",
    )
    if learned:
        c = d["compute"]
        must(c["device"] in ("cuda", "cpu") and c["seconds"] > 0, "Invalid fit resource report")
        if c["device"] == "cuda":
            must(0 < c["allocatedMiB"] <= c["reservedMiB"] < 2.2 * 1024, "CUDA budget exceeded")
        for k, v in d["fitted"].items():
            must(
                valid_hash(v["digest"])
                and len(v["loss"]) == 5
                and all(finite(x) and x >= 0 for x in v["loss"])
                and v["parameters"] == (10 if k == "constant" else 90)
                and 0 <= v["numpyGap"] < 1e-8,
                "Calibration summary changed",
            )
    candidates = d["candidates"]
    must(list(candidates) == cfg["candidates"], "Unregistered sweep")
    eligible = {}
    controls = None
    for name, result in candidates.items():
        if not learned and name in ("constant", "adaptive"):
            must(result == dict(skipped="insufficient-active-training", passed=False), "Unsupported fit")
            continue
        score = evaluation(result, d["development"], plan, "dev")
        compare = [r["reference"] for r in result["controls"].values()]
        must(controls is None or compare == controls, "Baseline changed across candidates")
        controls = compare
        if result["passed"]:
            eligible[name] = score
    choice = None
    if eligible:
        best = max(eligible.values())
        choice = next(k for k, v in eligible.items() if v >= best - 0.005)
    must(choice == d["selected"], "Wrong development choice")


def diagnostics(note, d):
    must(
        note["plan"] == PLAN
        and note["development"] == digest(d)
        and note["usedForSelection"] is False
        and set(note["splits"]) == {"train", "development"},
        "Invalid diagnostic scope",
    )
    slots = {"unowned", "person", "building", "wall", "sky", "vegetation", "opening", "ground", "other"}
    detail = note["activeDevelopment"]
    must(
        set(detail) == {"underFive", "atLeastFive"}
        and sum(r["images"] for r in detail.values()) == d["development"]["active"],
        "Incomplete active diagnostic",
    )
    for r in detail.values():
        expect = {"previous", "direct", "interior", *d["fitted"]} if r["images"] else set()
        must(
            set(r["luma"]) == expect
            and 0 <= r["groups"] <= r["images"]
            and all(0 <= v <= 510 for v in r["luma"].values()),
            "Invalid area error summary",
        )
    for name, part in note["splits"].items():
        s = d["training" if name == "train" else name]
        area = part["area"]
        must(
            set(area) == {"small", "medium", "large"}
            and all(0 <= v["active"] <= v["images"] for v in area.values())
            and all(sum(v[k] for v in area.values()) == s[k] for k in ("images", "active")),
            "Wrong area totals",
        )
        must(set(part["byStatus"]) == {"inactive", "active"}, "Unexpected diagnostic cohort")
        for status, m in part["byStatus"].items():
            n = s["active"] if status == "active" else s["images"] - s["active"]
            if not n:
                must(m is None, "Unexpected diagnostic samples")
                continue
            frac = m["fraction"]
            must(
                m["images"] == n
                and set(frac) == slots
                and min(frac.values()) >= 0
                and abs(1 - sum(frac.values())) < 1e-10
                and 0 <= m["medianBuilding"] <= 1,
                "Invalid owner fractions",
            )


def verify(report):
    public_fields(report)
    plan = read(HERE / "thor17_plan.json")
    supplemental = read(HERE / "thor17_transfer_plan.json")
    must(
        digest(plan) == PLAN and digest(supplemental) == TRANSFER and supplemental["parent"] == PLAN,
        "Registration changed",
    )
    must(
        report["version"] == plan["id"]
        and report["enabled"] is False
        and report["transferPlan"] == TRANSFER,
        "Invalid research status",
    )
    d = report["development"]
    development(d, plan)
    diagnostics(report["diagnostic"], d)
    parity = report["parity"]
    if d["selected"] == "constant":
        must(
            parity["images"] == d["development"]["images"]
            and parity["compared"] == parity["images"] * 15
            and 0 <= parity["maxDelta"] < 1e-8,
            "Application arithmetic mismatch",
        )
    else:
        must(parity is None, "Unexpected arithmetic replay")
    for subset in ("train", "development"):
        n = plan["population"][subset]["images"]
        meta = report["panel"][subset]
        must(
            histogram(meta["sources"]) == n
            and set(meta["sources"]) <= {"mys", "dy", "xhs"}
            and histogram(meta["threads"]) == n
            and set(meta["threads"]) <= {"1", "2", "3"}
            and meta["cpu"] == n
            and meta["aethon"] <= n,
            "Invalid panel accounting",
        )
    supplement = report["supplement"]
    must(
        0
        <= supplement["authors"]
        <= supplement["selected"]
        <= supplement["credited"]
        <= supplement["labels"]
        and 0 <= supplement["urban"] <= supplement["selected"] <= 640
        and supplement["selected"] <= 4 * supplement["authors"]
        and supplement["remainingAuthors"] + supplement["priorAuthors"] == supplement["authors"] < 20
        and 0 <= supplement["remainingUrban"] <= min(supplement["urban"], supplement["remainingAuthors"])
        and supplement["photosDownloaded"] == 0,
        "Invalid transfer roster",
    )
    a = report["audit"]
    if d["selected"] is None:
        must(a is None and report["auditPanel"] is None, "Ineligible audit")
        return
    all_frames = report["auditPanel"]
    must(
        all_frames["images"] == d["membership"]["eligible"]
        and histogram(all_frames["reasons"]) == all_frames["images"]
        and all_frames["active"] == all_frames["reasons"].get("active", 0)
        and all_frames["active"]
        <= all_frames["conditional"]
        <= all_frames["suggested"]
        <= all_frames["images"]
        and all_frames["cpu"] == all_frames["images"]
        and histogram(all_frames["threads"]) == all_frames["images"]
        and set(all_frames["threads"]) <= {"1", "2", "3"}
        and 0
        < all_frames["workerSeconds"][0]
        <= all_frames["workerSeconds"][1]
        <= all_frames["totalWorkerSeconds"],
        "Invalid independent panel counts",
    )
    must(
        a
        and a["plan"] == PLAN
        and a["development"] == digest(d)
        and a["selected"] == d["selected"]
        and a["frames"] == d["membership"]["eligible"]
        and a["enabled"] is False,
        "Invalid audit record",
    )
    main = a["main"]
    must(
        a["frames"] == main["support"]["images"] + a["unstable"] and a["unstable"] >= 0,
        "Missing audit samples",
    )
    for key in ("active", "suggested", "conditional"):
        must(0 <= all_frames[key] - main["support"][key] <= a["unstable"], "Impossible stable subset")
    for row in (main, a["largerPerson"]):
        if row is None:
            continue
        s = row["support"]
        support(s)
        must(s["images"] == s["groups"] <= main["support"]["images"], "COCO grouping changed")
        evaluation(row["score"], s, plan, "audit")
    if a["largerPerson"]:
        must(
            a["largerPerson"]["support"]["images"] <= d["membership"]["largerPerson"],
            "Wrong larger subset",
        )
    must(a["passed"] is main["score"]["passed"], "Unregistered decision criterion")


def parity_check(root, dev, theta):
    """Compare 15 numeric bands per development frame with a local JS process."""
    import subprocess

    from thor17_data import images, np
    from thor17_model import cached, predict

    batches = cached(root, "development", images(root)["development"])
    fields = {
        "previous",
        "reason",
        "interior",
        "counts",
        "actual",
        "hasPeople",
        "eligibleOwner",
        "suggested",
    }
    entries = [{k: v for k, v in r["features"].items() if k in fields} for r in batches]
    params = np.asarray(theta["theta"])
    must(theta["mode"] == "constant" and params.shape == (2, 5, 1), "Unexpected calibration")
    data = dict(entries=entries, theta=params[:, :, 0].tolist())
    out = subprocess.run(
        ["node", str(HERE / "thor17_check.js")],
        check=True,
        input=json.dumps(data, allow_nan=False).encode(),
        stdout=subprocess.PIPE,
        timeout=30,
    )
    replay = np.asarray(json.loads(out.stdout))
    baseline = predict(dev.features, "constant", theta)
    must(replay.shape == baseline.shape and np.isfinite(replay).all(), "Invalid numeric replay")
    return dict(
        images=len(replay), compared=int(replay.size), maxDelta=float(abs(replay - baseline).max())
    )


def audit_panel(folder, rows, dev):
    """Count the entire application cohort before reference stability filtering."""
    from thor17_data import SPEC, np
    from thor17_frames import verify_frame
    from thor17_panel import load

    threads = Counter()
    reasons = Counter()
    cpu = suggested = conditional = 0
    seconds = []
    for row in rows:
        path = row["digest"] + ".json"
        raw = load(folder / "panel" / "audit" / path, row, dev["worker"])
        app = verify_frame(folder / "frames" / "audit" / path, row, dev["worker"], dev["implementation"])
        must(
            app["owner"] == raw["content"]
            and app["seconds"] == raw["report"]["seconds"]
            and app["threads"] == raw["threads"],
            "Independent worker ledger changed",
        )
        threads[str(raw["threads"])] += 1
        cpu += int(set(raw["report"]["devices"].values()) == {"CPU"})
        seconds.append(app["seconds"])
        reasons[app["features"]["reason"]] += 1
        suggested += int(app["features"]["actual"])
        conditional += int(app["features"]["suggested"] == SPEC["control"]["base"])
    return dict(
        images=len(rows),
        cpu=cpu,
        threads=dict(threads),
        active=reasons["active"],
        suggested=suggested,
        conditional=conditional,
        reasons=dict(reasons),
        workerSeconds=np.percentile(seconds, [50, 90]).round(3).tolist(),
        totalWorkerSeconds=round(float(np.sum(seconds)), 3),
    )


def private_summary(root):
    """Use only the private caches for recalculation. Reference maps stay closed."""
    from thor17_data import SPEC, counts, guard, images, office, old, worker
    from thor17_diagnostic import measured
    from thor17_evaluate import score
    from thor17_frames import implementation, verify_frame
    from thor17_model import historical, predict
    from thor17_panel import load

    folder = office(root)
    roster = old.load(folder / "independent.json")
    d = old.load(folder / "development.json")
    lock = old.load(folder / "selection.json")
    must(
        d["implementation"] == implementation()
        and d["worker"] == worker()
        and lock["plan"] == PLAN
        and d["membership"] == roster["summary"]
        and roster["plan"] == PLAN
        and lock["population"] == digest(roster) == d["population"]
        and lock["development"] == digest(d)
        and lock["selected"] == d["selected"],
        "Inconsistent research cache",
    )
    development(d, SPEC)
    blocks = historical(root)
    must(
        d["training"] == blocks["train"].support and d["development"] == blocks["development"].support,
        "Incorrect support in stored report",
    )
    dev = blocks["development"]
    for name, result in d["candidates"].items():
        if result.get("skipped"):
            continue
        model = None
        if name in d["fitted"]:
            model = old.load(folder / (name + ".json"))
            must(digest(model) == d["fitted"][name]["digest"], "Weights do not match")
        bands = predict(dev.features, name, model)
        must(result == score(dev, bands, "dev"), "Development measurement changed")
    must(lock["winner"] == d["fitted"].get(d["selected"], {}).get("digest"), "Wrong frozen winner")
    parity = (
        parity_check(root, dev, old.load(folder / "constant.json"))
        if d["selected"] == "constant"
        else None
    )
    panel = {}
    for name, rows in images(root).items():
        threads = Counter()
        cpu = aethon = 0
        for row in rows:
            guard()
            filename = row["digest"] + ".json"
            raw = load(folder / "panel" / name / filename, row, d["worker"])
            app = verify_frame(
                folder / "frames" / name / filename, row, d["worker"], d["implementation"]
            )
            info = raw["report"]
            must(
                app["owner"] == raw["content"]
                and app["threads"] == raw["threads"]
                and app["seconds"] == info["seconds"],
                "Application and worker ledgers disagree",
            )
            cpu += int(set(info["devices"].values()) == {"CPU"})
            aethon += int(bool(info["adapters"].get("aethon")))
            threads[str(raw["threads"])] += 1
        panel[name] = dict(
            threads=dict(threads), cpu=cpu, aethon=aethon, sources=counts(rows)["sources"]
        )
    from thor17_identity import supplement as credited_candidates

    transfer = old.load(folder / "transfer" / "independent.json")
    must(
        transfer == credited_candidates(root) and digest(transfer) == roster["transfer"],
        "Inconsistent supplemental source",
    )
    supplement = transfer["stats"]
    audit = None
    panel_audit = None
    if d["selected"] is not None:
        audit = old.load(folder / "audit.json")
        panel_audit = audit_panel(folder, roster["images"], d)
    else:
        must(
            not any(
                (folder / path).exists()
                for path in ("masks.bin", "audit.json", "panel/audit", "frames/audit")
            ),
            "Unexpected access to the independent sample",
        )
    note = old.load(folder / "diagnostic.json")
    must(measured(root) == note, "Diagnostic values changed")
    result = dict(
        version=SPEC["id"],
        enabled=False,
        transferPlan=TRANSFER,
        diagnostic=note,
        parity=parity,
        panel=panel,
        supplement=supplement,
        development=d,
        audit=audit,
        auditPanel=panel_audit,
    )
    verify(result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path)
    cli.add_argument("--export", action="store_true")
    args = cli.parse_args()
    if args.export and not args.study:
        cli.error("A local study is required for export.")
    summary = private_summary(args.study) if args.study else None
    if args.export and not OUTPUT.exists():
        OUTPUT.write_bytes(
            (json.dumps(summary, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode()
        )
    public = read(OUTPUT)
    verify(public)
    if args.study:
        must(public == summary, "Public summary differs from the sealed measurements")
    dev = public["development"]
    print(
        public["version"],
        "choice",
        dev["selected"],
        "audit",
        (public["audit"] or {}).get("passed"),
        "enabled",
        public["enabled"],
    )
    print("Verified", digest(public))


if __name__ == "__main__":
    main()
