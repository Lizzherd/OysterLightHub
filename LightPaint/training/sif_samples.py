"""Prepare Sif feature caches using the production JS sampler and the original YuNet pipeline.

All images, hashes and per-image features stay in the private research folder.
The destination is a separate file. No photo labels are read by the sampler.
"""

import argparse
import json
import struct
import subprocess
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import cv2 as cv
from fit import TARGETS, partition
from near_duplicates import image

HERE = Path(__file__).resolve().parent
FACE_HASH = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
STATE = threading.local()


def read(path):
    return [json.loads(s) for s in path.read_text("utf-8-sig").splitlines() if s.strip()]


def hash_file(path):
    payload = path.read_bytes()
    if path.suffix.lower() in {".json", ".ndjson"}:
        payload = payload.replace(b"\r\n", b"\n")
    return sha256(payload).hexdigest()


def locate(bgr, detector):
    """Reproduce extract.candidate geometry, including the confidence threshold."""
    if getattr(STATE, "face", None) is None:
        STATE.face = cv.FaceDetectorYN.create(str(detector), "", (320, 320), 0.72, 0.3, 1500)
    height, width = bgr.shape[:2]
    scale = min(2.0, 704 / max(height, width))
    view = cv.resize(
        bgr,
        (round(width * scale), round(height * scale)),
        interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR,
    )
    STATE.face.setInputSize((view.shape[1], view.shape[0]))
    found = STATE.face.detect(view)[1]
    if found is None:
        return
    faces = sorted((f for f in found if f[2] / scale >= 23), key=lambda f: -f[2] * f[3] * f[-1])
    if not faces or faces[0][-1] < 0.78 or (len(faces) > 1 and faces[1][2] > 0.47 * faces[0][2]):
        return
    f = faces[0]
    x, y, w, h = (f[:4] / scale).tolist()
    return {
        "width": width,
        "height": height,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "score": float(f[-1]),
        "points": (f[4:14].reshape(5, 2) / scale).tolist(),
    }


@contextmanager
def session():
    proc = subprocess.Popen(
        ["node", str(HERE / "sif_samples.js")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=HERE,
    )
    try:
        contract = json.loads(proc.stdout.readline())
        if contract["targets"] != TARGETS["light"]:
            raise ValueError("Mismatched sampler target order")

        def send(bgr, face):
            if not face:
                return None
            raw = json.dumps(face, allow_nan=False).encode("ascii")
            proc.stdin.write(struct.pack("<I", len(raw)))
            proc.stdin.write(raw)
            proc.stdin.write(cv.cvtColor(bgr, cv.COLOR_BGR2RGB).tobytes())
            proc.stdin.flush()
            value = json.loads(proc.stdout.readline())
            if value is not None and len(value) != len(contract["names"]):
                raise ValueError("Mismatched sampler feature order")
            return value

        yield contract, send
        proc.stdin.write(struct.pack("<I", 0))
        proc.stdin.close()
        if proc.wait(30) != 0:
            raise RuntimeError("Feature sampler failed")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        if not proc.stdin.closed:
            proc.stdin.close()
        proc.stdout.close()


def prepare(manifest, observations, detector, output, split, jobs):
    if hash_file(detector) != FACE_HASH:
        raise ValueError("Use the YuNet model corresponding to the measured features")
    if output.resolve() in (manifest.resolve(), observations.resolve(), detector.resolve()):
        raise ValueError("Use a separate feature cache")
    folder = manifest.resolve().parent
    items = read(manifest)
    meta = {r["id"]: r for r in items}
    obs = read(observations)
    if len(meta) != len(items) or len({r["id"] for r in obs}) != len(obs):
        raise ValueError("Unique image IDs required")
    samples = [
        r
        for r in obs
        if "light" in r
        and not r.get("excluded")
        and (split == "all" or partition(r["author"]) == split)
    ]
    if not samples:
        raise ValueError("No eligible faces")

    def decode(index):
        r = samples[index]
        photo = meta[r["id"]]
        file = (folder / photo["file"]).resolve(strict=True)
        if not file.is_relative_to(folder) or hash_file(file) != r["bytesHash"]:
            raise ValueError("Input bytes changed")
        if any(photo[k] != r[k] for k in ("source", "author", "work")):
            raise ValueError("Metadata changed")
        bgr = image(folder, photo)
        face = locate(bgr, detector)
        if not face or abs(face["score"] - r["quality"]) > 0.00055:
            raise ValueError("Face locator differs from the observations")
        return bgr, face

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".pending")
    valid = Counter()
    cv.setNumThreads(1)
    with (
        session() as (contract, send),
        ThreadPoolExecutor(max_workers=jobs) as pool,
        tmp.open("w", encoding="utf8") as f,
    ):
        print(
            json.dumps(
                dict(
                    **contract,
                    schema="OysterLightLab/SifCache/1",
                    split=split,
                    sourceDigest=hash_file(observations),
                    detector=FACE_HASH,
                )
            ),
            file=f,
        )
        # Limit the number of decoded frames waiting for Node to 2 * jobs.
        tasks = {}
        for i, row in enumerate(samples):
            for j in range(i, min(len(samples), i + 2 * jobs)):
                if j not in tasks:
                    tasks[j] = pool.submit(decode, j)
            data, face = tasks.pop(i).result()
            x = send(data, face)
            valid["accepted" if x is not None else "fallback"] += 1
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "id",
                            "author",
                            "work",
                            "source",
                            "views",
                            "interest",
                            "hash",
                            "mirror",
                            "bytesHash",
                            "scene",
                            "light",
                            "quality",
                        )
                    }
                    | {"sif": x},
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                file=f,
            )
            if (i + 1) % 500 == 0:
                print(i + 1, "/", len(samples), dict(valid), flush=True)
    tmp.replace(output)
    print(output.name, len(samples), dict(valid), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "observations", "detector", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", choices=["all", "train", "validation", "test"], default="all")
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=2)
    prepare(**vars(parser.parse_args()))
