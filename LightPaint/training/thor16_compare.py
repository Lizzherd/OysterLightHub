"""Local-only numerical parity check on training or development frames.

This uses a private child process with an anonymous input pipe. No source
images, identifiers, labels or fitted weights are stored by the JS helper.
Training mode uses a synthetic zero-weight affine head, never a holdout.
"""

import argparse
import base64
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from thor16_cache import ade_pixels, cos_pixels, ranges
from thor16_data import CLASSES, HERE, old, plan, private, require, verify
from thor16_model import DOMAINS, Block, adjustments_for
from thor16_review import verify as review
from thor16_train import heads


def test_heads():
    params = [np.zeros((5, 2)).tolist(), np.zeros(5).tolist()]
    item = dict(kind="affine", terms=["tree", "building"], slope=params, bias=params)
    return dict(strength=0.65, heads=[item, item])


def node(rgb, key, votes, candidate):
    pixel = np.empty((*rgb.shape[:2], 4), np.uint8)
    pixel[:, :, 3] = 255
    pixel[:, :, :3] = rgb
    record = dict(
        w=rgb.shape[1],
        h=rgb.shape[0],
        rgba=base64.b64encode(pixel.tobytes()).decode(),
        label=key,
        votes=votes.tolist(),
        candidate=candidate,
    )
    result = subprocess.run(
        ["node", str(HERE / "thor16_projection.js")],
        input=json.dumps(record),
        capture_output=True,
        check=True,
        timeout=30,
        encoding="utf8",
        env={**os.environ, "OYSTER_THOR_SPATIAL": "1"},
    )
    return json.loads(result.stdout)


def compare(root, domains, *, smoke=False):
    data = verify(root)
    folder = private(root)
    part = "train" if smoke else "development"
    if not smoke:
        report = old.load(folder / "result.json")
        review(report)
    records = {}
    for domain in domains:
        block = Block(root, domain, part)
        rows = data[domain][part]
        if domain == "ade":
            source = ranges(root / "eous-v1", None)
        records[domain] = {}
        for key in CLASSES:
            if smoke:
                candidate = test_heads()
            else:
                best = report["controls"][key]["key"]
                chosen = report["development"][key][best]
                candidate = dict(
                    strength=chosen["strength"], heads=heads(folder, report["fitting"], chosen["mode"])
                )
            y = block.shifted(adjustments_for(block, candidate["heads"]), candidate["strength"])
            take = np.flatnonzero((block.labels == key) & block.enabled)
            order = np.random.default_rng(6102).permutation(take)[:4]
            require(len(order) > 0, "Not enough active observations")
            gaps = []
            for index in order:
                row = rows[block.index[index]]
                rgb = cos_pixels(root, row) if domain == "portrait" else ade_pixels(source, row)
                result = node(rgb, key, block.counts[index], candidate)
                require(result["version"] == plan()["baseline"], "Inactive JS baseline")
                expected = block.tokens[block.key[index]][:, [3, 8, 17, 7, 2, 5, 6]]
                gaps.append(
                    [
                        np.max(np.abs(np.asarray(x) - b))
                        for x, b in zip(
                            [result["cells"], result["before"], result["after"]],
                            [expected, block.current[index], y[index]],
                            strict=True,
                        )
                    ]
                )
            diffs = np.max(gaps, axis=0)
            records[domain][key] = dict(
                frames=len(order),
                cellMax=float(diffs[0]),
                referenceMax=float(diffs[1]),
                projectionMax=float(diffs[2]),
            )
            print(domain, key, records[domain][key], flush=True)
            require(
                np.isfinite(diffs).all() and diffs[0] < 2e-5 and max(diffs[1:]) < 0.001,
                "Different predictions",
            )
    if not smoke:
        old.write(folder / "node-parity.json", dict(lock=old.sha(report["lock"]), development=records))
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--domain", choices=DOMAINS)
    args = cli.parse_args()
    if args.domain and not args.smoke:
        cli.error("Use both domains outside training checks")
    compare(args.root, [args.domain] if args.domain else DOMAINS, smoke=args.smoke)
