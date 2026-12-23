"""Memory-efficient execution for the existing, frozen CPU-only evaluations.

Disable retained ONNX Runtime work buffers, compare against normal execution
on development material, and resume only if labels and scores agree. The
model files, source pixels, crops and inference math remain unchanged.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
os.environ["OYSTER_APOLLO_LOW_MEMORY"] = "1"
os.environ.setdefault("DNNL_PRIMITIVE_CACHE_CAPACITY", "1")
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "1")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "LightPaint" / "training")]
import inference
import pyrois_guard_scan as setup
import sif_observation_data as sif
from inference import np


def parity_guard(root, model):
    example = next(setup.src.examples(root, "dev"))
    with np.load(example["cache"], allow_pickle=False) as ref:
        observed = model.observe(example)
        if set(observed) != set(ref.files):
            raise ValueError("Different cached keys")
        for k, v in observed.items():
            if not np.array_equal(v, ref[k]):
                raise ValueError(f"Storage setting changed {k}")
    print(
        "Confirmed exact replay of all Apollo and intermediate labels, scores and devices",
        flush=True,
    )


def parity_observer(root, model):
    file, rgb, _, digest = next(sif.views(root / "pyrois-lab", "dev"))
    reference = sif.prepared(file, digest)
    model.used.clear()
    if model.sif_face(rgb) != reference["face"]:
        raise ValueError("Locator changed")
    report = setup.scan(model, rgb)
    if report != reference["report"]:
        raise ValueError("Apollo grid changed")
    print("Confirmed exact replay of Sif development locator and Apollo scan", flush=True)


def run(root, part, check=lambda: None):
    if inference.compute.MODE != "cpu":
        raise ValueError("CPU audit only")
    if part == "sif":
        model = inference.Models(adapters=False)
        parity_observer(root, model)
        check()
        original = sif.prepared

        def safe(*args):
            entry = original(*args)
            check()
            return entry

        from unittest import mock

        # Reuse the verified sessions only within this local, bounded call.
        with (
            mock.patch.object(sif, "prepared", safe),
            mock.patch.object(sif.inference, "Models", lambda adapters=False: model),
        ):
            sif.prepare(root / "pyrois-lab")
    else:
        model = setup.Recorder()
        parity_guard(root, model)
        check()
        setup.capture(root, part, model, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", choices=["dev", "test", "sif"])
    a = p.parse_args()
    run(a.root, a.part)
