"""Check the optional tree projection or reconstruct it from the separately locked trial.

Running without arguments needs only the project and the study's Python dependencies.
Reconstruction takes --root ROOT and reads the approved local trial. Only --export
can create the public projection. An existing file is never replaced.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from thor16_data import PLAN, old, private, require
from thor16_review import verify

HERE = Path(__file__).resolve().parent
ASSET = HERE.parent / "assets" / "thor16-tree.json"
CHECKSUM = "d550b7452fadea6aec4e7f29effde3e60590bb2de5ae5bdca77f781ffd9c98d9"
TERMS = [
    "area",
    "concentration",
    "texture",
    "contrast",
    "edge",
    "bright",
    "dark",
    "entropy",
    "tree",
    "building",
]


def check_layer(layer, count):
    require(isinstance(layer, list) and len(layer) == 2, "Expected a matrix and a bias")
    weights, bias = layer
    require(len(weights) == len(bias) == 5, "Changed output count")
    require(all(len(row) == count for row in weights), "Changed feature count")
    require(
        all(type(x) in (int, float) and math.isfinite(x) for row in [*weights, bias] for x in row),
        "Invalid coefficient",
    )


def fold(layer):
    """Specialize the last two design columns to (tree=1, building=0)."""
    check_layer(layer, 10)
    matrix, bias = layer
    return [[row[:8] for row in matrix], [v + row[8] for v, row in zip(bias, matrix)]]


def convert(trial, report):
    require(
        trial["format"] == "OysterLightLab/ThorOwnerResearch/1"
        and trial["version"] == report["protocol"]["id"]
        and trial["source"] == old.sha(report["lock"])
        and trial["protocol"] == PLAN
        and trial["reference"] == report["protocol"]["baselineSha256"]
        and trial["enabled"] is False
        and set(trial["classes"]) == {"tree"},
        "Wrong trial or approval",
    )
    entry = trial["classes"]["tree"]
    require(entry["name"] == "confidence-1.00" and entry["strength"] == 1, "Changed candidate")
    require(len(entry["heads"]) == 2, "Missing projection")
    values = []
    for head, record in zip(entry["heads"], report["fitting"]["history"]["confidence"], strict=True):
        require(
            head["terms"] == TERMS
            and head["kind"] == "confidence"
            and old.sha(head) == record["digest"],
            "Changed fitted head",
        )
        values.append([fold(head[key]) for key in ("slope", "bias")])
    raw = (json.dumps(values, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")
    require(hashlib.sha256(raw).hexdigest() == CHECKSUM, "Not the approved tree projection")
    return raw


def review(root=None, export=False):
    report = old.load(HERE / "thor16_validation.json")
    require(
        verify(report)["accepted"] == ["tree"]
        and report["lock"]["selected"]["tree"] == "confidence-1.00"
        and report["protocol"]["baseline"] == "1.4.0",
        "No tree-only approval",
    )
    source = HERE.parent / "assets" / "thor14-spatial.json"
    require(
        hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == report["protocol"]["baselineSha256"],
        "Unverified parent model",
    )
    require(not export or root is not None, "--export requires --root")
    reference = None
    if root is not None:
        reference = convert(old.load(private(root) / "trial.json"), report)
        if export and not ASSET.exists():
            with ASSET.open("xb") as dest:
                dest.write(reference)
    raw = ASSET.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == CHECKSUM, "Wrong tree parameters")
    require(reference is None or raw == reference, "Mismatch with the approved local trial")
    values = json.loads(raw)
    require(len(values) == 2 and all(len(head) == 2 for head in values), "Invalid package")
    for head in values:
        for layer in head:
            check_layer(layer, 8)
    return dict(
        version="1.6.0", enabled=False, treeParameters=180, sha256=CHECKSUM, rebuilt=root is not None
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--export", action="store_true")
    opts = cli.parse_args()
    print(review(opts.root, opts.export))
