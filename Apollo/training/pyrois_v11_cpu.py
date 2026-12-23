"""CPU-only fallback for remaining *frozen confirmations* under display memory pressure.

Training, selection, and the reference sample always come from CUDA. Invoke only
after locking the actual weights and measuring the real holdout on the GPU.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import apollo_compute as compute
import cv2 as cv
import inference
import numpy as np
import pyrois as py
import pyrois_data as data
import pyrois_evaluate as metrics
import pyrois_v11_data as inputs
import pyrois_v11_report as report
from registry import model_path


class CPU:
    def __init__(self):
        if (
            compute.ACTIVE != "cpu"
            or data.sha(model_path("face")) != py.BASE
            or data.sha(model_path("locator")) != data.LOCATOR
        ):
            raise ValueError("Need verified CPU reference")
        self.net = compute.session(inference.ort, model_path("face"), threads=2, force_cpu=True)
        self.evidence = {}

    def network(self):
        return self.net

    def enforce(self):
        if compute.name(self.net) != "CPU":
            raise ValueError("Provider drift")

    def stamp(self):
        return {
            "device": "CPU",
            "cv": cv.__version__,
            "onnx": inference.ort.__version__,
            "numpy": np.__version__,
            "reason": "Desktop VRAM reserve, frozen verification only",
            "matchedCuda": self.evidence,
        }

    def patch(self, rgb, det):
        cx, cy, w, h, _ = det
        return inference.crop_square(rgb, cx, cy - 0.035 * h, 1.68 * max(w, h))

    def raw(self, net, rgb):
        x = inference.tensor(rgb, (512, 512))
        return net.run(None, {net.get_inputs()[0].name: x})[0][0]

    def parity(self, root, states):
        part = "test"
        rows = [r for r in inputs.records(root, part) if r["det"] is not None][:24]
        models = {name: py.compile_model(s, experimental=True) for name, s in states.items()}
        observed = {key: [] for key in ["base", *states]}
        with inputs.archive(root, part) as z:
            for i, r in enumerate(rows):
                rgb, label = inputs.decode(z, r, part)
                crop, where, inside = self.patch(rgb, r["det"])
                square = cv.resize(crop, (512, 512))
                logits = self.raw(self.net, square)
                truth = metrics.REAL[label[where]]
                result, _ = metrics.compare_frame(
                    r,
                    logits,
                    square,
                    where,
                    inside,
                    len(crop),
                    truth,
                    label[where] != 255,
                    label[where] == 18,
                    models,
                    i == 0,
                )
                for key, v in observed.items():
                    v.append(result[key])
        errors = {}
        with np.load(root / "v11/test-scores.npz", allow_pickle=False) as z:
            for key, records in observed.items():
                if list(z["group"][: len(rows)]) != [data.source_key(r["key"]) for r in rows]:
                    raise ValueError("Reference sample drift")
                a = metrics.aggregate(np.stack(records).sum(0))
                b = metrics.aggregate(z[key][: len(rows)].sum(0))
                err = max(
                    abs(a[name] - b[name]) for name in ("meanIoU", "meanBoundaryF1", "skinIoU")
                )
                if err > 0.0005:
                    raise ValueError("Reference agreement inadequate")
                errors[key] = err
        self.evidence = {"frames": len(rows), "maxAbsoluteError": errors}
        print("Parity", self.evidence, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    folder = root / "v11"
    inputs.check()
    lock = data.read(folder / "selection.json")
    version = lock["choice"]
    digest = lock["frozenSha256"]
    sample = data.read(folder / "test-confirmation.json")
    if (
        lock["protocol"] != inputs.LOCK
        or report.choose(lock) != (version, lock["devPassed"])
        or data.sha(folder / "frozen.json") != digest
    ):
        raise ValueError("Changed selection")
    if sample["provider"] != "CUDA" or sample["confirmedSha256"] != digest:
        raise ValueError("Missing accelerator reference")
    previous = py.FILE.with_name("pyrois-1.0.0-rc.1.json")
    if data.digest(previous.read_bytes().replace(b"\r\n", b"\n")) != py.EXPERIMENTS["1.0.0-rc.1"]:
        raise ValueError("Wrong prior model")
    states = {"prior": data.read(previous), version: data.read(folder / "frozen.json")}
    cv.setNumThreads(1)
    engine = CPU()
    engine.parity(root, states)
    for group in ("rendertest", *inputs.VIEWS):
        target = folder / f"{group}-confirmation.json"
        if not target.exists():
            result = metrics.evaluate(root, group, states, supplement=inputs, engine=engine)
            result["confirmedSha256"] = digest
            data.write(target, result)
        if data.read(target)["confirmedSha256"] != digest:
            raise ValueError("Wrong confirmation digest")
        print("Completed", group, flush=True)


if __name__ == "__main__":
    main()
