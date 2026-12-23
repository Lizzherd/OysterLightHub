"""Holdout-only Open Images data. Derive independent context and four lighting targets.

Never fit or choose a model from these rows. Source annotations select accounts,
not regions. Apply the original portrait background segmentation pipeline with
person exclusion and no unavailable person contrast measurement.
"""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
from background import measure
from segment import B0_SHA256, mask_file, pixels
from surface_candidate import records
from thor_grid import measure as context
from thor_open import files, write_rows


def estimator(checkpoint, backend="cpu", profile=None):
    import onnxruntime as ort

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != B0_SHA256:
        raise ValueError("Incorrect SegFormer-B0 model")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    provider = {"cpu": "CPUExecutionProvider", "dml": "DmlExecutionProvider"}[backend]
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"Requested {provider} is unavailable")
    if backend == "dml":
        opt.enable_mem_pattern = False
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if profile:
        opt.enable_profiling = True
        opt.profile_file_prefix = str(profile)
    net = ort.InferenceSession(str(checkpoint), opt, providers=[provider])
    net.disable_fallback()
    if net.get_providers()[0] != provider:
        raise RuntimeError(f"Requested {provider}, got {net.get_providers()}")
    print("SegFormer B0 runtime", ort.__version__, "providers", net.get_providers(), flush=True)
    return net


def segmentation(engine, image):
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    t = (
        cv.resize(image, (512, 512), interpolation=cv.INTER_LINEAR).astype(np.float32) / 255.0 - mean
    ) / std
    z = engine.run(
        None, {engine.get_inputs()[0].name: np.ascontiguousarray(t.transpose(2, 0, 1)[None])}
    )[0][0]
    label = z.argmax(0).astype("uint8")
    z -= z.max(0)
    np.exp(z, out=z)
    conf = np.clip(255.0 / z.sum(0) + 0.5, 0, 255).astype("uint8")
    return cv.imencode(".png", np.vstack([label, conf]))[1].tobytes()


def verify_dml(cache, checkpoint):
    """Numerically compare CPU and DirectML without replacing any accepted masks."""
    import json
    import tempfile

    import onnxruntime as ort

    cv.setNumThreads(1)
    previous = {r["id"]: r for r in records(cache / "photo-audit.ndjson")}
    proposals = [r for r in records(cache / "candidates.ndjson") if r["id"] in previous]
    original = [r for r in proposals if previous[r["id"]].get("backend", "cpu") == "cpu"]
    candidates = original if len(original) >= 10 else proposals
    if len(candidates) < 10:
        raise ValueError("Prepare the audit before verifying the provider")
    sample = candidates[:: max(1, 10 * (len(candidates) // 100))][:10]

    def decode(data):
        return cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)

    if candidates is original:
        bases = [decode(mask_file(cache / "b0", r).read_bytes()) for r in sample]
    else:
        cpu = estimator(checkpoint, "cpu")
        bases = [decode(segmentation(cpu, pixels(cache, r))) for r in sample]
        del cpu

    differences, confidences = [], []
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        dml = estimator(checkpoint, "dml", Path(temp) / "thor-dml")
        for rec, base in zip(sample, bases, strict=True):
            if (
                hashlib.sha256((cache / rec["file"]).read_bytes()).hexdigest()
                != previous[rec["id"]]["digest"]
            ):
                raise ValueError("Unexpected audit source")
            image = decode(segmentation(dml, pixels(cache, rec)))
            if image.shape != (256, 128) or base.shape != image.shape:
                raise ValueError("Unexpected paired mask geometry")
            differences.append(int((image[:128] != base[:128]).sum()))
            confidences.append(float(np.abs(image[128:].astype(int) - base[128:]).mean()))
        profile = Path(dml.end_profiling())
        del dml
        events = json.loads(profile.read_text("utf-8"))

    total = Counter()
    for event in events:
        provider = event.get("args", {}).get("provider")
        if provider:
            total[provider] += 1
    if total["DmlExecutionProvider"] == 0:
        raise RuntimeError("DirectML did not execute any profiled nodes")
    detail = dict(
        ort=ort.__version__,
        images=len(sample),
        maskPixels=len(sample) * 128 * 128,
        differentLabels=sum(differences),
        maxImageConfidenceMAE=max(confidences),
        profiledNodes=total,
    )
    print(json.dumps(detail), flush=True)
    if sum(differences) > 0.001 * detail["maskPixels"] or max(confidences) > 0.5:
        raise ValueError("Check DML segmentation drift before using the audit results")
    return detail


def process(cache, checkpoint, backend="cpu"):
    cv.setNumThreads(1)
    files(cache)
    proposals = list(records(cache / "candidates.ndjson"))
    if len({r["author"] for r in proposals}) != len(proposals):
        raise ValueError("Duplicate photographer")
    folder = cache / "b0"
    folder.mkdir(exist_ok=True)
    previous = {}
    path = cache / "photo-audit.ndjson"
    if path.is_file():
        previous = {r["id"]: r for r in records(path)}
    net = None
    summary = []
    sources = Counter()
    excluded = Counter()
    for rec in proposals:
        file = (cache / rec["file"]).resolve()
        if not file.is_relative_to(cache.resolve()):
            raise ValueError("Audit image outside the input folder")
        if not file.is_file():
            continue
        data = file.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        dest = mask_file(folder, rec)
        row = previous.get(rec["id"])
        if row and row["digest"] == digest and dest.is_file():
            if row["author"] != rec["author"] or row["sample"] != rec["sampling"]:
                raise ValueError("Mismatched audit")
        else:
            if not data.startswith(b"\xff\xd8\xff") or len(data) > 3200000:
                raise ValueError("Unexpected audit image")
            try:
                image = pixels(cache, rec)
            except (ValueError, cv.error):
                excluded["decode"] += 1
                continue
            h, w = image.shape[:2]
            if min(h, w) < 180 or max(h / w, w / h) > 2.5:
                excluded["geometry"] += 1
                continue
            if net is None:
                net = estimator(checkpoint, backend)
                print("Resuming audit with", len(previous), "existing rows", flush=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(segmentation(net, image))
            tmp.replace(dest)
            target = measure(folder, rec, cache, True)
            features = context(cache, rec)
            assert target["id"] == features["id"]
            row = {**target, **features, "digest": digest, "sample": rec["sampling"], "backend": backend}
        sources[rec["sampling"]] += 1
        summary.append(row)
        if len(summary) % 100 == 0:
            print("Prepared holdout", len(summary), flush=True)
    if not summary:
        raise ValueError("No audit images")
    write_rows(path, summary)
    print(
        "Prepared independent holdout",
        len(summary),
        dict(sources),
        "excluded",
        dict(excluded),
        "backends",
        dict(Counter(r.get("backend", "cpu") for r in summary)),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--backend", choices=("cpu", "dml"), default="cpu")
    p.add_argument(
        "--verify-dml", action="store_true", help="Compare ten masks without replacing existing data"
    )
    args = p.parse_args()
    cache, checkpoint = args.root / "thor-next", args.root / "segformer-b0" / "model.onnx"
    if args.verify_dml:
        verify_dml(cache, checkpoint)
    else:
        process(cache, checkpoint, args.backend)
