"""Verify published Loki plans, evidence boundaries and optional offline regressions.

The default check needs only the Python standard library. No network,
photographs, CUDA, source archives or private research caches are used.
"""

import argparse
import json
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
STUDIES = (
    "robust",
    "framing",
    "anchor",
    "mask",
    "steady",
    "pi",
    "rt",
    "projected",
    "sampling",
    "guard",
    "bound",
)
PYTHON_CASES = ["loki_checks.py", "loki_fresh_checks.py", "loki_framing_bridge.py"] + [
    f"loki_{v}_checks.py" for v in STUDIES
]
JS_CASES = ["loki.test.js", "loki-framing.test.js", "surface-conditional.test.js"]


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    def reject(value):
        raise ValueError(f"Nonfinite value in {path.name}: {value}")

    return json.loads(path.read_text("utf8"), parse_constant=reject)


def check_links():
    linked = 0
    for path in HERE.glob("LOKI*.md"):
        content = path.read_text("utf8")
        for item in re.findall(r"\]\(([^()]+)\)", content):
            if item.startswith(("https://", "http://", "#")):
                continue
            local = (HERE / item.split("#")[0]).resolve()
            check(local.is_relative_to(PROJECT) and local.exists(), f"{path.name}: missing {item}")
            linked += 1
        for command in re.findall(r"LightPaint/training/(loki[\w.-]*\.py)", content):
            check((HERE / command).is_file(), f"{path.name}: missing {command}")
    return linked


def package():
    formal = HERE.parent / "assets" / "loki.json"
    statements = read(formal)
    check(
        statements["version"] == "1.2.0"
        and read(formal.with_name("surface-model.json"))["version"] == "1.0.0",
        "Review formal versions",
    )
    plans = {}
    reports = {}
    for key in STUDIES:
        path = HERE / f"loki-{key}-plan.json"
        plans[key] = read(path)
        reports[key] = read(HERE / f"loki-{key}.json")
        check(digest(path) == reports[key]["protocol"], f"Changed {key} research plan")
    for k in ("pi", "rt", "projected"):
        check(reports[k]["model"] == reports["pi"]["model"], f"Changed {k} estimator")
        check(plans[k]["modelPlan"] == reports["steady"]["protocol"], f"Changed {k} estimator plan")
    check(
        plans["pi"]["fixedModelSha256"]
        == plans["rt"]["fixedModelSha256"]
        == plans["projected"]["model"]
        == reports["pi"]["model"],
        "Unregistered external estimator",
    )
    for k, n in [("pi", 500), ("rt", 225)]:
        r = reports[k]
        p = plans[k]
        lamps = {start + offset for start in p["starts"] for offset in range(5)}
        check(
            len(lamps) == 25 and len(set(p["inputs"])) == 5 and set(p["inputs"]) <= lamps,
            "Invalid lamp partition",
        )
        check(
            r["photos"] == n and r["sourcePhotos"] * 5 == n and r["targetPhotos"] * 5 == 4 * n,
            "Unexpected image count",
        )
        check(
            all(v["transferConcern"] for v in r["screen"].values())
            if k == "rt"
            else not r["screen"]["passed"],
            f"Review {k} assessment",
        )
    a = plans["sampling"]
    g = plans["guard"]
    b = plans["bound"]
    check(
        set(a["directory"]) == set(a["fit"] + [a["review"]])
        and not {"main", "elm"}.intersection(a["directory"]),
        "Unauthorized sampling split",
    )
    check(
        a["fit"] == g["training"] == b["sourceBuildings"] and a["review"] not in g["training"],
        "Sampling carryover",
    )
    check(
        reports["sampling"]["lighting"] == a["lightingSha256"] == digest(formal),
        "Unexpected lighting estimator",
    )
    check(
        g["samplingPlan"] == reports["sampling"]["protocol"]
        and b["baseProtocol"] == reports["guard"]["protocol"],
        "Changed cross-fit plan",
    )
    check(
        reports["guard"]["weightFile"] == b["modelFile"] == reports["bound"]["weightFile"],
        "Refit before third panel",
    )
    check(
        reports["guard"]["backend"] == reports["bound"]["backend"] == reports["sampling"]["backend"],
        "Changed DMS environment",
    )
    frames = reports["sampling"]["fit"]["population"]["sourceFrames"]
    for k in ("original", "shifted"):
        check(reports["guard"][k]["population"]["sourceFrames"] == frames, "Missing panel cameras")
    third = reports["bound"]["compact"]["population"]
    check(third["sourceFrames"] + third["missingThirdSource"] == frames, "Changed camera selection")
    for version in reports["sampling"]["screen"].values():
        check(not version["clearedForDeployment"], "Changed sampling deployment status")
    check(
        all(any(v.values()) for v in reports["guard"]["screen"].values())
        and all(reports["bound"]["screen"].values()),
        "Changed guard status",
    )
    missing = read(HERE / "loki-olat-acquisition.json")
    status = missing["assets"]
    check(
        status["missingMasks"] + status["missingFrames"] == missing["incompleteAssets"],
        "Acquisition totals disagree",
    )
    check(
        status["missingSourceFrames"] + status["missingTargetFrames"] == status["missingFrames"],
        "Invalid missing-lamp count",
    )
    for item in PYTHON_CASES:
        check((HERE / item).is_file(), "Missing test " + item)
    for item in JS_CASES:
        check((HERE.parent / "tests" / item).is_file(), "Missing test " + item)
    print(f"Checked {len(STUDIES)} protocol/report pairs and {check_links()} local documentation links.")
    print("Formal Loki 1.2.0, class fallback 1.0.0. Sampling studies kept separate.")
    print("Published OpenIllumination acquisition record, missing assets:", missing["incompleteAssets"])


def run(cmd, pattern):
    r = subprocess.run(
        cmd,
        check=False,
        cwd=PROJECT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf8",
        errors="replace",
        timeout=180,
    )
    count = re.search(pattern, r.stdout, re.MULTILINE)
    if (
        r.returncode != 0
        or not count
        or int(count.group(1)) == 0
        or re.search(r"^# skipped [1-9]|^OK \(skipped=", r.stdout, re.MULTILINE)
    ):
        print(r.stdout, file=sys.stderr)
        raise SystemExit("Offline regression failure or unexpected skip")
    return int(count.group(1))


def suite():
    total = 0
    for case in PYTHON_CASES:
        n = run([sys.executable, "-B", "-X", "utf8", str(HERE / case)], r"^Ran (\d+) tests? in")
        total += n
        print(case, n)
    n = run(
        [
            "node",
            "--test",
            "--test-reporter=tap",
            *[str(HERE.parent / "tests" / item) for item in JS_CASES],
        ],
        r"^# pass (\d+)",
    )
    print("Node", n)
    print("Offline tests passed:", total + n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--offline-suite", action="store_true", help="Also run the local Python and Node regressions."
    )
    args = p.parse_args()
    package()
    if args.offline_suite:
        suite()
