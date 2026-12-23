"""Independent check of web import geometry on four public development frames only.

This diagnostic uses the same high-quality browser bitmap-to-canvas conversion
as the application's local image import. It is separate from the 1800 x 1132
worker test and does not change the frozen score. Requires Node, Playwright and
installed Chrome. All image bytes travel locally through anonymous pipes.
"""

import argparse
import json
import os
import subprocess
import time
from hashlib import sha256
from pathlib import Path

from eous_hd_data import HERE, cv, np, pixels, require, stamp, verify, write
from eous_hd_metrics import Frame, compare
from eous_hd_model import reference
from eous_hd_replay import candidate
from eous_hd_transfer import urban_model
from eous_views import model, predict


def browser(job, row):
    raw = (job / "camera" / (row["key"] + ".png")).read_bytes()
    require(sha256(raw).hexdigest() == row["image"], "Original public PNG mismatch")
    run = subprocess.run(
        ["node", str(HERE / "eous_hd_canvas.js")],
        input=raw,
        check=False,
        capture_output=True,
        timeout=80,
    )
    if run.returncode:
        raise RuntimeError(run.stderr.decode("utf8", "replace")[:800])
    info = json.loads(run.stderr)
    result = cv.imdecode(np.frombuffer(run.stdout, np.uint8), cv.IMREAD_COLOR)
    require(result is not None and result.shape == (1133, 1800, 3), "Invalid Chromium canvas")
    return cv.cvtColor(result, cv.COLOR_BGR2RGB), info


def check(root, *, limit=None):
    job = root / "eous-hd"
    records = verify(job)
    chosen = {}
    for r in records["rows"]["development"]:
        chosen.setdefault(r["sequence"], r)
    require(len(chosen) == 4, "Unexpected development groups")
    head = candidate(job)
    os.environ["OYSTER_EOUS_ADAPTER"] = "0"
    os.environ["OYSTER_APOLLO_BASELINE"] = "1"
    net = model("cpu")
    import inference

    inference.THREADS = 1
    baseline = []
    test = []
    elapsed = []
    identity = None
    for i, row in enumerate(chosen.values()):
        rgb, info = browser(job, row)
        if identity is None:
            identity = info
        require(identity == info, "Browser changed")
        truth = reference(
            job,
            cv.resize(pixels(job, row, label=True), (1800, 1133), interpolation=cv.INTER_NEAREST_EXACT),
        )
        t = time.monotonic()
        views = predict(net, rgb)
        require(net.devices() == {"ade2": "CPU"}, "Unexpected provider")
        proposal = urban_model(rgb, views, head)
        elapsed.append(time.monotonic() - t)
        frame = Frame(truth, views["a"], row["sequence"])
        baseline.append(frame.evaluate(views["a"], views["p"]))
        test.append(frame.evaluate(*proposal))
        print("Canvas frame", i + 1, "of", len(chosen), "seconds", round(elapsed[-1], 2), flush=True)
        if limit and i + 1 >= limit:
            return
    result = dict(
        geometry=[1800, 1133],
        selected=stamp(head),
        browser=identity,
        enabled=False,
        stage="Development-only diagnostic. First image per development recording. No held-out photos, no score substitution.",
        inputs="Chromium high-quality Canvas drawImage and PNG toBlob. Nearest exact masks.",
        medianModelSeconds=round(float(np.median(elapsed)), 3),
        effects=compare(baseline, test),
    )
    write(job / "canvas.json", result)
    print("Independent Canvas check", result["effects"]["delta"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    check(a.root, limit=a.limit)
