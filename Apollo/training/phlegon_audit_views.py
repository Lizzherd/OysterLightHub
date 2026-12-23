"""Post-hoc Phlegon deployment check on the 60 fixed MIT holdout views.

Do not use these measurements to select an adapter. Only write aggregate
statistics to a private job folder. Dense masks are temporary. Each pass uses
one large model. Keep test scene IDs, images and material maps out of releases.
"""

import argparse
import gc
import json
import os
import sys
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inference as infer
import phlegon as ph
import regions
import torch
from inference import cv, np
from PIL import Image
from train_phlegon import MAPPING, PROTOCOL, check, encode, top_scores

HEIGHT, WIDTH = 342, 512
infer.THREADS = 2
torch.set_num_threads(2)
cv.setNumThreads(1)


def population(test, cache):
    for name in sorted(n for n in test.namelist() if n.endswith("/meta.json")):
        prefix = name[: -len("meta.json")]
        key = sha256((PROTOCOL + prefix).encode()).hexdigest()
        meta = json.loads(test.read(name))
        check(meta["building"] == "everett", "Expected test building")
        rng = np.random.default_rng(int(key[:12], 16))
        directions = rng.choice(25, 2, replace=False)
        with Image.open(BytesIO(test.read(prefix + "materials_mip2.png"))) as src:
            check(src.mode == "P" and src.size == (1500, 1000), "Unexpected mask")
            # Read source labels at the actual preview-space pixel locations.
            original = MAPPING[np.asarray(src)]
            sampled = MAPPING[np.asarray(src.resize((WIDTH, HEIGHT), Image.Resampling.NEAREST))]
        for item in ("chrome", "gray"):
            box = (meta.get(item) or {}).get("bounding_box")
            if box:
                x, y, w, h = (box[k] for k in ("x", "y", "w", "h"))
                sampled[
                    max(0, int(y * HEIGHT / 4000) - 4) : int((y + h) * HEIGHT / 4000) + 5,
                    max(0, int(x * WIDTH / 6000) - 4) : int((x + w) * WIDTH / 6000) + 5,
                ] = 255
        se = np.ones((5, 5), np.uint8)
        eligible = np.flatnonzero((sampled != 255) & (cv.erode(sampled, se) == cv.dilate(sampled, se)))
        with np.load(cache / (key + ".npz"), allow_pickle=False) as f:
            check(str(f["split"]) == "test" and str(f["protocol"]) == PROTOCOL, "Unexpected split")
            check(np.array_equal(f["directions"], directions), "Wrong light direction")
            labels = f["y"].reshape(2, -1)
        for j, direction in enumerate(directions):
            pos = rng.choice(eligible, 1536, replace=False)
            check(np.array_equal(sampled.flat[pos], labels[j]), "Cached targets differ")
            yi, xi = np.unravel_index(pos, (HEIGHT, WIDTH))
            y = ((yi + 0.5) * 1000 / HEIGHT).astype(int)
            x = ((xi + 0.5) * 1500 / WIDTH).astype(int)
            check(np.array_equal(original[y, x], labels[j]), "Source pixel mapping differs")
            yield dict(
                path=prefix + f"dir_{direction}_mip2.jpg",
                key=key,
                view=j,
                pos=pos,
                index=(y, x),
                target=labels[j] + 1,
            )


def frame(test, rec):
    rgb = cv.cvtColor(
        cv.imdecode(np.frombuffer(test.read(rec["path"]), np.uint8), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB
    )
    check(rgb.shape == (1000, 1500, 3), "Unexpected preview size")
    return rgb


def scene_pass(test, items, tmp):
    net = infer.Models()
    for i, rec in enumerate(items):
        sem, conf = net.scene(frame(test, rec))
        np.savez(tmp / f"scene-{i}.npz", sem=sem, conf=conf)
    return net.devices()


def object_pass(test, items, tmp):
    net = infer.Models()
    for i, rec in enumerate(items):
        rgb = frame(test, rec)
        instances = net.instances(rgb)
        classes = np.array([k for k, _, _ in instances], np.int64)
        scores = np.array([score for _, score, _ in instances], np.float64)
        masks = np.array([np.packbits(mask) for _, _, mask in instances], np.uint8)
        np.savez(
            tmp / f"objects-{i}.npz",
            ids=classes,
            scores=scores,
            masks=masks,
            faces=np.asarray(net.faces(rgb), np.float64),
        )
    return net.devices()


class Serial(infer.Models):
    """Release the previous accelerator model before loading another one."""

    def __init__(self):
        super().__init__(adapters=True)
        self.observed = {}
        self.current = None

    def switch(self, key):
        if self.current == key:
            return
        self.observed.update(self.devices())
        self.used.clear()
        self.nets.clear()
        self.dms = None
        self.current = key
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, key, *args):
        self.switch(key)
        return super().run(key, *args)

    def material(self, image):
        self.switch("material")
        return super().material(image)


class Replay:
    """Input-only replay, preserving the live gates and the map exporter."""

    def __init__(self, tmp, i, net):
        self.live = net
        self.parts = {}
        self.faces_seen = {}
        self.crops = {}
        with np.load(tmp / f"scene-{i}.npz", allow_pickle=False) as data:
            self.sem, self.conf = data["sem"], data["conf"]
        with np.load(tmp / f"objects-{i}.npz", allow_pickle=False) as data:
            self.detections = [
                (int(k), float(s), np.unpackbits(m).reshape(self.sem.shape).astype(bool))
                for k, s, m in zip(data["ids"], data["scores"], data["masks"], strict=True)
            ]
            self.face_list = data["faces"].tolist()

    def scene(self, rgb):
        return self.sem, self.conf

    def instances(self, rgb):
        return self.detections

    def faces(self, rgb):
        return self.face_list.copy()

    def person(self, rgb):
        key = rgb.shape, sha256(rgb.tobytes()).digest()
        if key not in self.parts:
            self.live.fused = False
            self.parts[key] = (self.live.person(rgb), self.live.fused)
        outputs, active = self.parts[key]
        self.fused = self.fused or active
        return tuple(a.copy() for a in outputs)

    def face_parts(self, rgb, det):
        key = tuple(det)
        if key not in self.faces_seen:
            self.faces_seen[key] = self.live.face_parts(rgb, det)
        return self.faces_seen[key]

    def material(self, rgb):
        if rgb.shape[:2] == self.ids.shape:
            return self.ids.copy(), self.p.copy()
        key = rgb.shape, sha256(rgb.tobytes()).digest()
        if key not in self.crops:
            self.crops[key] = self.live.material(rgb)
        return tuple(a.copy() for a in self.crops[key])


def live_logits(net, rgb, rec, cache):
    ids, p = net.material(rgb)
    view = infer.tensor(rgb, (WIDTH, HEIGHT), cv.INTER_LANCZOS4)
    with torch.inference_mode():
        dev = torch.from_numpy(view).to(net.dms_device)
        scores = net.dms.decoder(net.dms.encoder(dev), HEIGHT, WIDTH)[0].cpu().numpy()
    lookup = scores.reshape(46, -1)[:, rec["pos"]].T
    with np.load(cache / (rec["key"] + ".npz"), allow_pickle=False) as data:
        ref = data["x"].reshape(2, -1, 46)[rec["view"]]
    a, b = top_scores(ref)
    c, d = top_scores(lookup)
    label_gap = int((a != c).sum())
    confidence_gap = np.abs(d - b)
    return ids, p, label_gap, confidence_gap


def compare_ui(replay, rgb, stats):
    original = regions.indoor_background
    calls = []

    def observe(*args):
        zone = original(*args)
        calls.append(zone)
        return zone

    # Hold all other adapters constant. Only this local diagnostic process
    # opts in, restoring the previous environment before returning.
    replay.adapters = True
    with patch.dict(os.environ, {"OYSTER_PHLEGON_ADAPTER": "0"}):
        raw = regions.scan(replay, rgb)
    check(raw["adapters"]["phlegonPixels"] == 0, "Baseline unexpectedly calibrated")
    with (
        patch.dict(os.environ, {"OYSTER_PHLEGON_ADAPTER": "1"}),
        patch.object(regions, "indoor_background", observe),
    ):
        cal = regions.scan(replay, rgb)
    check(len(calls) == 1, "Missing adapter application")
    zone = calls[0]
    stats["viewsScanned"] += 1
    if zone is not None:
        stats["viewsWithZone"] += 1
    check(raw["signature"] == cal["signature"] and raw["mask"] == cal["mask"], "Geometry changed")
    check(raw["adapters"]["aethon"] == cal["adapters"]["aethon"], "Aethon changed")
    stats["identicalMasks"] += 1
    changed = cal["adapters"]["phlegonPixels"]
    stats["changedPreviewPixels"] += changed
    stats["viewsWithChangedScores"] += int(changed > 0)
    stats["viewsWithChangedNodes"] += int(raw["nodes"] != cal["nodes"])
    for a, b in zip(raw["nodes"], cal["nodes"], strict=True):
        stats["nodes"] += 1
        stats["changedNodes"] += int(a != b)
        check(
            {k: v for k, v in a.items() if k != "materials"}
            == {k: v for k, v in b.items() if k != "materials"},
            "Non-material fields changed",
        )
        if a["kind"] in ("instance", "person", "part") or a["label"] == "窗户":
            check(a == b, "Protected region changed")
        if a["materials"]:
            stats["nodesWithMaterials"] += 1
            stats["firstSuggestionChanged"] += int(a["materials"][0]["id"] != b["materials"][0]["id"])
        before = {v["id"]: v for v in a["materials"]}
        after = {v["id"]: v for v in b["materials"]}
        check(before.keys() == after.keys(), "Material set changed")
        for key, u in before.items():
            v = after[key]
            stats["suggestions"] += 1
            stats["changedSuggestionScores"] += int(u["confidence"] != v["confidence"])
            stats["newUncertain"] += int(not u["uncertain"] and v["uncertain"])
            stats["newCertain"] += int(u["uncertain"] and not v["uncertain"])
    return zone, changed


def summarize(sets):
    out = {}
    ids, p, q, target, zone, scene = [np.concatenate(values) for values in zip(*sets)]
    correct = ids == target
    accepted = ids > 0
    for name, valid in [("accepted", accepted), ("activeZone", zone & accepted), ("adjusted", p != q)]:
        check(valid.any(), "No calibration support")
        r = correct[valid]
        raw = p[valid].astype(float)
        cal = q[valid].astype(float)
        groups = scene[valid]
        errors = [(s - r) ** 2 for s in [raw, cal]]
        base, new = [float(v.mean()) for v in errors]
        scenes = np.unique(groups)
        paired = np.array([[v[groups == j].sum() for j in scenes] for v in errors])
        draws = np.random.default_rng(743).integers(0, len(scenes), (2000, len(scenes)))
        a, b = paired[:, draws].sum(axis=-1)
        out[name] = dict(
            pixels=len(r),
            scenes=len(scenes),
            correct=float(r.mean()),
            rawBrier=base,
            newBrier=new,
            gain=1 - new / base,
            improvedScenes=int((paired[1] < paired[0]).sum()),
            sceneBootstrap95=np.percentile(1 - b[a > 0] / a[a > 0], [2.5, 97.5]).tolist(),
        )
    return out


def fuse_pass(test, items, tmp, cache, report):
    net = Serial()
    stats = Counter()
    drift = []
    measures = []
    for i, rec in enumerate(items):
        rgb = frame(test, rec)
        replay = Replay(tmp, i, net)
        ids, p, diff, gap = live_logits(net, rgb, rec, cache)
        replay.ids, replay.p = ids, p
        drift.append(gap)
        stats["gridLabelChanges"] += diff
        if regions.person_seeds(replay.detections, replay.sem, replay.conf, replay.face_list):
            stats["viewsWithPersonSeed"] += 1
        zone, changed = compare_ui(replay, rgb, stats)
        q = p.copy()
        if zone is not None:
            q[zone] = ph.calibrate(ids[zone], p[zone])
        else:
            zone = np.zeros_like(ids, bool)
        check(np.count_nonzero(q != p) == changed, "Observed pixel count differs")
        k = rec["index"]
        measures.append((ids[k], p[k], q[k], rec["target"], zone[k], np.full(1536, i // 2)))
        if (i + 1) % 10 == 0:
            print("Live views", i + 1, "of", len(items), "scanned", stats["viewsScanned"], flush=True)
    drift = np.concatenate(drift)
    report["deployment"] = dict(stats)
    report["cachedGridComparison"] = dict(
        sampledPixels=len(drift),
        meanConfidenceGap=float(drift.mean()),
        maxConfidenceGap=float(drift.max()),
        differentTopIds=stats["gridLabelChanges"],
    )
    report["liveSample"] = summarize(measures)
    return {**net.observed, **net.devices()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    args.job.mkdir(parents=True, exist_ok=True)
    cache = args.root / "dms-pixels"
    check(ph.available(), "Verified adapter required")
    check(torch.cuda.is_available() or not args.require_cuda, "CUDA unavailable")
    report = dict(
        scope="Phlegon indoor MIT test preview replay, post hoc only",
        experiment="OYSTER_PHLEGON_ADAPTER",
        format="OysterLightLab/Apollo/PhlegonAudit/1",
        adapterSha256=sha256(ph.ASSET.read_bytes()).hexdigest(),
        torch=str(torch.__version__),
        ort=infer.ort.__version__,
        preview=[1500, 1000],
        devices={},
    )
    with (
        ZipFile(args.root / "realIllumination" / "test.zip") as test,
        TemporaryDirectory(dir=args.job) as tmp,
    ):
        items = list(population(test, cache))
        report["views"] = len(items)
        check(len(items) == 60, "Expected two light views from each of 30 scenes")
        for stage in (scene_pass, object_pass, fuse_pass):
            if stage == fuse_pass:
                devices = stage(test, items, Path(tmp), cache, report)
            else:
                devices = stage(test, items, Path(tmp))
            print(stage.__name__, devices, flush=True)
            report["devices"].update(devices)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if args.require_cuda:
        check(
            all(report["devices"].get(k) == "CUDA" for k in ("material", "objects", "ade2")),
            "Requested accelerator was not used",
        )
    result = encode(report)
    (args.job / "phlegon_audit_views.json").write_bytes(result)
    print(result.decode("utf8"))


if __name__ == "__main__":
    main()
