"""Capture the unmodified Apollo overview and intermediate labels for review.

CPU-only. No modification to inference.py, regions.py, the app or stored
photographs. The private caches are strictly tied to the visual review.
"""

import argparse
import base64
import os
import time
from pathlib import Path

import pyrois_guard_data as src
from inference import cv, np
from labels import FACE
from pyrois_guard_data import HERE, digest, inference
from regions import scan

inference.THREADS = 2
for key in (
    "OYSTER_APOLLO_BASELINE",
    "OYSTER_PYROIS_VERSION",
    "OYSTER_EOUS_ADAPTER",
    "OYSTER_AETHON_VERSION",
    "OYSTER_PHLEGON_ADAPTER",
):
    os.environ.pop(key, None)

# Compare only appearance labels, not numerical IDs across different frames.
KINDS = (
    "未知",
    "面部",
    "眼睛",
    "眉毛",
    "鼻子",
    "口腔",
    "上唇",
    "下唇",
    "头发",
    "眼镜",
    "帽子",
    "手",
    "手臂",
    "首饰",
    "其他",
)
ORDER = {name: k for k, name in enumerate(KINDS)}
OUTSIDE = len(KINDS) - 1
DEPS = (
    "inference.py",
    "regions.py",
    "aethon.py",
    "aethon_v12.py",
    "labels.py",
    "models.json",
    "assets/aethon-adapter.json",
    "assets/aethon-v12.json",
)


def configuration():
    return {f: digest(HERE.parent / f) for f in DEPS}


def place(region, left, top, array):
    y, x = region
    out = np.zeros((y.stop - y.start, x.stop - x.start), array.dtype)
    a = max(x.start, left)
    b = max(y.start, top)
    c = min(x.stop, left + array.shape[1])
    d = min(y.stop, top + array.shape[0])
    if a < c and b < d:
        out[b - y.start : d - y.start, a - x.start : c - x.start] = array[
            b - top : d - top, a - left : c - left
        ]
    return out


def stand_alone(z, conf, det, where):
    seg = np.array([ORDER.get(label, OUTSIDE) for label in FACE], np.uint8)[z]
    fx, fy, fw, fh, _ = det
    yy, xx = np.ogrid[: seg.shape[0], : seg.shape[1]]
    prior = ((xx + where[1].start - fx) / fw) ** 2 + ((yy + where[0].start - fy) / fh) ** 2
    gate = np.where(np.isin(z, (9, 14, 15, 17, 18)), 1.05, 0.64)
    seg[(conf <= 0.38) | (prior >= gate) | (z == 0) | (z == 16)] = 0
    return seg


class Recorder(inference.Models):
    """Capture model outputs without modifying them or their selection."""

    def person(self, patch):
        results = super().person(patch)
        frame = self.subject["rgb"]
        if not np.shares_memory(frame, patch) or patch.strides != frame.strides:
            raise ValueError("Unexpected person ROI")
        y, delta = divmod(patch.ctypes.data - frame.ctypes.data, frame.strides[0])
        x, rem = divmod(delta, frame.strides[1])
        if rem:
            raise ValueError("Unaligned person ROI")
        self.roi = (x, y, results)
        return results

    def face_parts(self, rgb, det):
        where, seg, confidence = super().face_parts(rgb, det)
        if np.allclose(det, self.subject["det"], rtol=0, atol=1e-5):
            if where != self.subject["where"] or self.captured:
                raise ValueError("Different crop")
            left, top, outputs = self.roi
            for array, name in zip(
                outputs, ("body", "bodyConfidence", "gear", "gearConfidence"), strict=True
            ):
                self.captured[name] = place(where, left, top, array)
            self.captured["face"] = stand_alone(seg, confidence, det, where)
            self.captured["faceConfidence"] = confidence.copy()
        return where, seg, confidence

    def observe(self, example):
        self.used.clear()
        self.subject = example
        self.captured = {}
        self.roi = None
        report = scan(self, example["rgb"])
        region = example["where"]
        mask = cv.imdecode(
            np.frombuffer(base64.b64decode(report["mask"]), np.uint8), cv.IMREAD_COLOR
        )
        owner = mask[region][:, :, 2]
        parts = mask[region][:, :, 1]
        nodes = report["nodes"]
        decoded = np.array([0] + [ORDER.get(n["label"], OUTSIDE) for n in nodes], np.uint8)
        main = np.array([False] + [n["kind"] == "person" for n in nodes], bool)
        labels = decoded[parts]
        labels[~main[owner] & (owner != 0)] = OUTSIDE
        if not self.captured:
            self.captured = {k: np.zeros(labels.shape, np.uint8) for k in ("body", "gear", "face")}
            for name in ("face", "body", "gear"):
                self.captured[name + "Confidence"] = np.zeros(labels.shape, np.float32)
            self.captured["matched"] = False
        else:
            self.captured["matched"] = True
        activations = owner[
            (labels > 0)
            & (labels <= 7)
            & (self.captured["face"] > 0)
            & (self.captured["face"] <= 7)
        ]
        person = np.bincount(activations).argmax() if len(activations) else 0
        eligible = (owner == person) & bool(person)
        devices = self.devices()
        if any(v != "CPU" for v in devices.values()):
            raise ValueError("Wrong backend")
        selected = report["adapters"]
        if (
            selected.get("pyroisExperiment")
            or selected.get("phlegonPixels")
            or selected.get("eous", {}).get("enabled")
        ):
            raise ValueError("Unexpected experiment")
        self.captured.update(
            merged=labels,
            samePerson=eligible,
            aethon=selected.get("aethonVersion", "inactive"),
            devices=",".join(sorted(devices)),
            source=example["sha"],
            protocol=src.LOCK,
        )
        self.subject = None
        self.roi = None
        return self.captured


def identity(cache, example):
    if cache["protocol"] != src.LOCK or cache["source"] != example["sha"]:
        raise ValueError("Unrelated cache")


def capture(root, part, model, check=lambda: None):
    import json

    from pyrois_data import write

    directory = root / "pyrois-lab" / (src.DEV if part == "dev" else src.TEST)
    state = directory / "scan.json"
    config = {
        "dependencies": configuration(),
        "protocol": src.LOCK,
        "collector": digest(Path(__file__)),
        "split": part,
    }
    if state.exists():
        if json.loads(state.read_text("utf8")) != config:
            raise ValueError("Different application code")
    else:
        write(state, config)
    start = time.monotonic()
    done, ran = 0, 0
    for example in src.examples(root, part):
        dest = example["cache"]
        if not dest.exists():
            arrays = model.observe(example)
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(dest)
            ran += 1
        with np.load(dest, allow_pickle=False) as cached:
            identity(cached, example)
        done += 1
        check()
        if done % 8 == 0 or ran == 1:
            print(
                part,
                done,
                "processed",
                ran,
                "new",
                round(time.monotonic() - start, 2),
                "seconds",
                flush=True,
            )
    print(part, done, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("parts", choices=["dev", "test"], nargs="+")
    args = parser.parse_args()
    model = Recorder()
    for part in args.parts:
        capture(args.private, part, model)
