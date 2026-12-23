"""Count application usage on the locked 16 portrait cases. Read-only, no new fitting.

Run python thor16_delivery.py ROOT on the original private cache. Uses Apollo
on CPU and the real Experience.prepare path, with neither Photoshop nor an AI
call. No image, identifier or per-image diagnostic is written to disk.
"""

import argparse
import base64
import json
import subprocess
from collections import Counter
from pathlib import Path

from thor16_panel import (
    HERE,
    cos_pixels,
    cv,
    official,
    old,
    plan,
    private,
    report_grid,
    require,
    reserved_rows,
    revision,
    verify,
)
from thor16_release import review


def check(root):
    review(root)
    verify(root)
    folder = private(root)
    trial = base64.b64encode((folder / "trial.json").read_bytes()).decode("ascii")
    record = old.load(folder / "trial-check.json")
    rows = reserved_rows(root, folder)
    # Use only the frozen integration list. Do not reopen the target block.
    result = old.load(HERE / "thor16_validation.json")
    frozen = old.load(folder / "owner.json")
    evidence = frozen["groups"]["portrait"]["tree"]
    picks = evidence["indices"]
    require(
        frozen["lock"] == old.sha(result["lock"]) == old.sha(old.load(folder / "lock.json"))
        and frozen["summary"] == result["panelSummary"]
        and old.sha(frozen) == "8223a1efd7d9d59f90341f7701bb30186b56c9c8bf74d431b837bceb536686ab",
        "Different panel record",
    )
    require(len(picks) == plan()["gates"]["panelPerClass"] == 16, "Different panel selection")
    worker_match = revision() == frozen["summary"]["portrait"]["worker"]
    panel, engine = official("cpu")
    totals = Counter()
    for count, i in enumerate(picks):
        rgb = cos_pixels(root, rows[i])
        ok, pixels = cv.imencode(".png", cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
        require(ok, "PNG failed")
        report = panel.process(engine, pixels.tobytes(), local_geometry=False)
        totals["ownerUnchanged"] += int(report_grid(report)[0].tolist() == evidence["counts"][count])
        payload = dict(
            pixels=base64.b64encode(pixels.tobytes()).decode("ascii"),
            report=report,
            trial=trial,
            record=record,
        )
        result = subprocess.run(
            ["node", str(HERE / "thor16_delivery.js")],
            input=json.dumps(payload).encode("utf8"),
            stdout=subprocess.PIPE,
            check=True,
            timeout=90,
        )
        flags = json.loads(result.stdout)
        require(all(type(x) is bool for x in flags.values()), "Invalid diagnostics")
        totals.update(flags)
        print(f"Application replay {count + 1}/{len(picks)}", flush=True)
    print(dict(workerUnchanged=worker_match, portraits=len(picks), **totals), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    check(cli.parse_args().root)
