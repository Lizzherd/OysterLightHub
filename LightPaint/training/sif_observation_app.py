"""Optional offline integration replay through the real AgPicasso prompt builder.

Uses the same CPU snapshots as the Sif measurement audit and never calls Astra.
Record only aggregate application coverage; do not export source records.
"""

import sys
from collections import Counter
from pathlib import Path

import sif_observation_audit as audit


def run(root):
    audit.src.check()
    audit.CLIENT = Path(__file__).with_suffix(".js")
    primary = audit.data.read(root / "sif-obs-1" / "confirmation.json")
    if primary["sourceSha256"] != audit.hashes() or primary["protocol"] != audit.LOCK:
        raise ValueError("Unexpected observer version")
    results = {}
    with audit.observer() as send:
        for part in audit.TEST:
            states = Counter()
            items = Counter()
            for name, rgb, _, digest in audit.src.views(root, part):
                entry = audit.src.prepared(name, digest)
                res = send(entry, rgb) if entry["face"] else {"state": "noLocator"}
                states[res.pop("state")] += 1
                items.update(res)
            if sum(states.values()) != primary["groups"][part]["frames"]:
                raise ValueError("Different source count")
            results[part] = {"states": dict(states), "reads": dict(items)}
    print(results)
    audit.data.write(root / "sif-obs-1" / "app-path-summary.json", results)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
