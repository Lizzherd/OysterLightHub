"""Stress-test the sealed Loki candidate on full-frame Bonn material samples.

This is a deliberately different domain. A texture fills the entire frame.
No ordinary room or object mask is available. Do not use these measurements
to choose, fit, calibrate or directly promote a version of Loki.
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from loki import (
    LABELS,
    MODELS,
    OLD,
    TARGETS,
    TREE,
    count_rows,
    digest,
    gain,
    matrix,
    metrics,
    old_prior,
    predict,
    require,
    rnd,
    save,
)
from loki_samples import cv, np, source, stats

NAMES = {"CORDUROY": "fabric", "FLOORTILE": "tile", "PINKTILE": "tile"}
PROTOCOL = "Loki/Bonn-stress/1"
# Local libjpeg audit of all 19,683 JPEGs reports premature end of data
# for three files. Exclude each affected packet, including its input frames.
BAD = {
    "574b715e5fec266db34a432c1196199390a558806de00f12e8b000189a5b71f3",
    "d34194467296ef4b0f91a66eefb430ac5b0d59fd984b0f5724fb5ececb18d67b",
    "7ed9ead351d54eb307538aa75c5760675d21e822753878df7f1bb499a955cad0",
}


def packets(view):
    # Sort by the documented running number, not archive order. Select three
    # disjoint 25-direction groups of five inputs and 20 response directions.
    seed = (PROTOCOL + "/" + view + "/").encode()
    order = sorted(range(81), key=lambda i: sha256(seed + bytes([i])).digest())
    return [(order[i : i + 5], order[i + 5 : i + 25]) for i in (0, 25, 50)]


def measure(archive, key):
    with ZipFile(archive) as z:
        views = defaultdict(list)
        for path in z.namelist():
            if path.lower().endswith(".jpg"):
                views[Path(path).parent.name].append(path)
        require(len(views) == 81, "Expected the original Bonn 81-view JPEG package")
        for i, view in enumerate(sorted(views)):
            files = sorted(views[view], key=lambda name: int(Path(name).name.split()[0]))
            require(len(files) == 81 and len(set(files)) == 81, "Invalid frame list")

            def decode(j, color=False, files=files):
                raw = np.frombuffer(z.read(files[j]), np.uint8)
                mode = cv.IMREAD_COLOR if color else cv.IMREAD_GRAYSCALE
                image = cv.imdecode(raw, mode)
                require(
                    image is not None and image.shape[0] == image.shape[1],
                    "Use the Bonn square JPEG texture swatches",
                )
                # Common 256-pixel extent avoids favoring higher resolution samples.
                if image.shape[0] != 256:
                    image = cv.resize(image, (256, 256), interpolation=cv.INTER_AREA)
                if color:
                    return cv.cvtColor(image, cv.COLOR_BGR2RGB)
                return image

            mask = {key: np.arange(256 * 256)}
            for j, (x, y) in enumerate(packets(view)):
                if any(sha256(z.read(files[t])).hexdigest() in BAD for t in x + y):
                    continue
                inputs = [source(decode(k, True), mask) for k in x]
                target = stats([decode(k) for k in y], mask)
                yield {
                    "key": view + "-" + str(j),
                    "building": archive.stem,
                    "input": inputs,
                    "target": target,
                }
            if (i + 1) % 27 == 0:
                print(archive.stem, i + 1, "views", flush=True)


def evaluate(folder, out):
    valid = json.loads((out / "loki-validation.json").read_text("utf8"))
    require(
        valid["selected"] == TREE and valid["artifactDigests"][TREE] == digest(MODELS / "loki.json"),
        "Use only the already selected candidate",
    )
    model = json.loads((MODELS / "loki.json").read_text("utf8"))
    result = {
        "protocol": PROTOCOL,
        "lockedModel": digest(MODELS / "loki.json"),
        "candidate": TREE,
        "reference": OLD,
        "targets": TARGETS,
        "viewsPerSwatch": 81,
        "lightingDirectionsAvailable": 81,
        "packetsPerView": 3,
        "sourceCountPerPacket": 5,
        "responseCountPerPacket": 20,
        "unusedDirectionsPerView": 6,
        "resizeTo": 256,
        "use": "stress only, full-frame material photographs outside indoor deployment conditions",
        "excludedCorruptFrames": len(BAD),
        "swatches": {},
    }
    for name, key in NAMES.items():
        file = folder / (name + ".zip")
        if name == "CORDUROY" and not file.exists():
            file = folder / "UBO_CORDUROY256.zip"
        require(key in LABELS, "No reference material")
        data = matrix(list(measure(file, key)), {key: old_prior(key)})
        skipped = 81 * 3 - len(data["source"]) // 5
        require(0 <= skipped <= len(BAD), "Incomplete view set")
        prior = metrics(data, data["old"])
        m = metrics(data, predict(data, model))
        difference = gain(m["mae"], prior["mae"])
        result["swatches"][name] = {
            "material": key,
            "archiveSha256": digest(file),
            "excludedPackets": skipped,
            "inputs": count_rows(data),
            "measuredMedian": [rnd(v) for v in np.median(data["y"], axis=0)],
            "referenceMAE": [rnd(v) for v in prior["mae"]],
            "candidateMAE": [rnd(v) for v in m["mae"]],
            "gainByTargetPct": [rnd(v) for v in difference],
            "meanGainPct": rnd(difference.mean()),
        }
        print(name, count_rows(data), "mean gain", rnd(difference.mean()), flush=True)
    save(out / "loki-bonn.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    evaluate(args.archives, args.run)


if __name__ == "__main__":
    main()
