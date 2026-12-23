"""Create an opt-in local preview after approval, with no changes to application files.

Run `python thor16_trial.py ROOT` after confirmation. The output remains under
ROOT/thor15/apollo. Only passing classes are addressable. An empty report
produces no usable package. Check it locally from LightPaint/training with
OYSTER_THOR_SPATIAL=1 and `node thor16_trial.js ROOT`. Only pass a decoded
owner image from the same Apollo overview and the exact source preview.
"""

import argparse
from pathlib import Path

from thor16_data import CLASSES, PLAN, digest, old, plan, private, require, verify
from thor16_review import verify as review
from thor16_train import heads

FORMAT = "OysterLightLab/ThorOwnerResearch/1"


def release(root):
    verify(root)
    folder = private(root)
    report = old.load(folder / "result.json")
    lock = old.load(folder / "lock.json")
    require(report["lock"] == lock and report["audited"], "Await independent confirmation")
    decision = review(report)
    permitted = set(decision["accepted"])
    require(permitted <= set(CLASSES) and report["enabled"] is False, "Invalid approval")
    out = folder / "trial.json"
    manifest = folder / "trial-check.json"
    if not permitted:
        require(not out.exists(), "Unexpected package for a rejected study")
        record = dict(format=FORMAT, protocol=PLAN, classes=[], enabled=False)
    else:
        entries = {}
        for k in sorted(permitted):
            name = lock["selected"][k]
            config = report["development"][k][name]
            params = heads(folder, report["fitting"], config["mode"])
            entries[k] = dict(name=name, strength=config["strength"], heads=params)
        data = dict(
            format=FORMAT,
            version=plan()["id"],
            enabled=False,
            protocol=PLAN,
            reference=plan()["baselineSha256"],
            source=old.sha(lock),
            classes=entries,
        )
        if out.exists():
            require(old.load(out) == data, "Refusing to replace existing weights")
        else:
            old.write(out, data, compact=True)
        record = dict(
            format=FORMAT, protocol=PLAN, enabled=False, classes=sorted(entries), digest=digest(out)
        )
    if manifest.exists():
        require(old.load(manifest) == record, "Refusing to replace approval")
    else:
        old.write(manifest, record)
    print("Local-only preview", record, flush=True)
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    release(cli.parse_args().root)
