"""Apply the locked region candidate to the original Phlegon MIT transfer split.
Only RGB enters Apollo. Store local summaries after inference. Do not publish
the per-scene directory. The raw scene and person analysis uses CPU. DMS
supports CUDA. Nothing learned from these four buildings is deployed.
"""

import argparse
import json
import os
import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import inference
import numpy as np
import phlegon_fit_regions as fit
import phlegon_regions as runner
from PIL import Image
from train_phlegon import BUILDINGS, MAPPING, PROTOCOL

cv = runner.cv
DATA = "MIT-mip2-region-transfer/v1"
RULES = {
    "minScenes": 120,
    "minGainRaw": 2.0,
    "minGainPooled": 0.0,
    "minTrustedRetention": 0.74,
    "maxLossTrustedPrecision": 0.005,
    "maxIncreaseCommonBrier": 0.028,
    "commonScenes": 25,
    "maxECERise": 0.005,
    "positiveBuildings": 3,
    "minPerBuildingGain": -3.0,
    "pairedLowerBound": 0.0,
}


def index(root, additional=False):
    # Same two lighting directions as the long-standing pixel audit.
    for source in ["train"] if additional else ["test", "train"]:
        counts = runner.Counter()
        expected = BUILDINGS[
            "train" if additional else ("test" if source == "test" else "validation")
        ]
        with ZipFile(root / (source + ".zip")) as z:
            for name in sorted(n for n in z.namelist() if n.endswith("/meta.json")):
                meta = json.loads(z.read(name))
                building = meta["building"]
                if building not in expected:
                    continue
                counts[building] += 1
                prefix = name[: -len("meta.json")]
                key = sha256((PROTOCOL + prefix).encode()).hexdigest()
                rng = np.random.default_rng(int(key[:12], 16))
                for i, direction in enumerate(rng.choice(25, 2, replace=False)):
                    yield {
                        "archive": z,
                        "prefix": prefix,
                        "meta": meta,
                        "building": building,
                        "group": key,
                        "i": i,
                        "d": int(direction),
                        "key": key + "-" + str(i),
                    }
        if dict(counts) != expected:
            raise ValueError("Unexpected MIT population")


def target(item, h, w):
    with Image.open(
        BytesIO(item["archive"].read(item["prefix"] + "materials_mip2.png"))
    ) as im:
        if im.mode != "P" or im.size != (1500, 1000):
            raise ValueError("Unexpected indexed material mask")
        gt = (
            MAPPING[np.asarray(im.resize((w, h), Image.Resampling.NEAREST))].astype(
                np.int16
            )
            + 1
        )
    gt[gt == 256] = 0
    for probe in ("chrome", "gray"):
        box = (item["meta"].get(probe) or {}).get("bounding_box")
        if box:
            a, b, c, d = (box[k] for k in ("x", "y", "w", "h"))
            gt[
                max(0, int(b * h / 4000) - 4) : int((b + d) * h / 4000) + 5,
                max(0, int(a * w / 6000) - 4) : int((a + c) * w / 6000) + 5,
            ] = 0
    gt = gt.astype(np.uint8)
    se = np.ones((5, 5), np.uint8)
    gt[cv.erode(gt, se) != cv.dilate(gt, se)] = 0
    return gt


def start(options):
    import torch

    for name in (
        "OYSTER_PHLEGON_ADAPTER",
        "OYSTER_EOUS_ADAPTER",
        "OYSTER_PYROIS_VERSION",
        "OYSTER_APOLLO_BASELINE",
    ):
        os.environ.pop(name, None)
    inference.THREADS = 2
    torch.set_num_threads(2)
    out = options.run
    out.mkdir(parents=True, exist_ok=True)
    nets = runner.Replay("cpu")
    if runner.compute.ACTIVE == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.085)
        nets.dms_device = "cuda"
    ts = time.monotonic()
    for i, item in enumerate(index(options.archives, options.additional), 1):
        dest = out / (item["key"] + ".json")
        if dest.is_file():
            continue
        if (runner.available_mb() or 99999) < options.reserve:
            raise MemoryError("Resume after releasing RAM")
        raw = item["archive"].read(
            item["prefix"] + "dir_" + str(item["d"]) + "_mip2.jpg"
        )
        rgb = cv.cvtColor(
            cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB
        )
        if rgb.shape != (1000, 1500, 3):
            raise ValueError("Unexpected MIT dimensions")
        if options.edge != 1500:
            rgb = cv.resize(
                rgb,
                (options.edge, round(options.edge * 2 / 3)),
                interpolation=cv.INTER_AREA,
            )
        mat, p = nets.material(rgb)
        report = nets.extract(rgb, mat, p)
        records = runner.claims_for(report, mat, target(item, *mat.shape))
        fit.dump(
            dest,
            {
                "protocol": DATA,
                "scene": item["group"],
                "slot": item["i"],
                "building": item["building"],
                "direction": item["d"],
                "edge": options.edge,
                "photo": sha256(raw).hexdigest(),
                "claims": records,
            },
        )
        if i % 10 == 0 or i == 1 or i == (1644 if options.additional else 386):
            print(
                i,
                item["building"],
                nets.devices(),
                round(time.monotonic() - ts, 2),
                flush=True,
            )
        if options.limit and i >= options.limit:
            return


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("archives", type=Path)
    arg.add_argument("run", type=Path)
    arg.add_argument(
        "--additional",
        action="store_true",
        help="Use the other eight buildings in a separate folder",
    )
    arg.add_argument("--reserve", type=int, default=3700)
    arg.add_argument("--edge", type=int, choices=[704, 1500], default=1500)
    arg.add_argument("--limit", type=int, default=0)
    start(arg.parse_args())
