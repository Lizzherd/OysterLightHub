"""Preserve measured plastic pixels while changing composition on MIT train.

No target lights or response values are decoded. This diagnostic tests the
sensitivity of already fitted profiles on cameras they have seen. It cannot
measure predictive accuracy, select a profile or justify a deployment.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from loki import HERE, MODELS, predict, valid
from loki_fresh_data import digest, read, require, sha, write
from loki_fresh_fit import replay, short
from loki_fresh_samples import (
    HEIGHT,
    WIDTH,
    components,
    features,
    frame_terms,
    neighborhood,
    region,
)
from loki_fresh_samples import LOCK as SAMPLE_LOCK
from loki_highlight_calibration import profile_weight
from loki_highlight_mix import mix_weight
from loki_highlight_pairs import config as mix_config
from loki_robust_fit import buildings, groups, mean_by
from loki_samples import cv, directions, find_scenes, masks, np, scene_key

LOCK = "abf1e17ff3814b8641b4e0dcb2279d27d38cd0d8ea3b8ba1ea4932850649d841"
PLAN = HERE / "loki-framing-plan.json"
REPORT = HERE / "loki-framing.json"


def config(base=None):
    raw = PLAN.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == LOCK, "Changed composition study")
    if base is not None:
        dest = base / PLAN.name
        if not dest.exists():
            dest.write_bytes(raw)
        require(
            sha(dest.read_bytes().replace(b"\r\n", b"\n")) == LOCK, "Different study in this workspace"
        )
    return read(PLAN)


def source_index(base, plan):
    info = read(base / "components.json")
    source = base / "mit.npz"
    require(
        info["protocol"] == SAMPLE_LOCK and digest(source) == info["samples"], "Incompatible feature file"
    )
    with np.load(source, allow_pickle=False) as z:
        use = z["label"] == plan["material"]
        d = {k: z[k][use] for k in ("x", "building", "view", "scene", "patch")}
    _, camera = groups(d["scene"])
    keys = np.column_stack([camera, d["patch"]])
    require(len(d["x"]) == plan["rows"] and len(set(camera)) == plan["cameras"], "Wrong sample count")
    require(len(np.unique(keys, axis=0)) == plan["patches"], "Wrong patch count")
    obs = np.column_stack([keys, d["view"]])
    require(
        len(obs) == len(np.unique(obs, axis=0)) and np.isin(d["view"], range(5)).all(),
        "Wrong source lights",
    )
    return d, info["samples"]


def window(positions, width, height, crop):
    """Translate all material pixels without scaling or creating a new mask."""
    w, h = crop
    require(0 < w <= width and 0 < h <= height, "Invalid crop")
    require(
        len(positions) and ((0 <= positions) & (positions < width * height)).all(), "Invalid positions"
    )
    y, x = np.divmod(positions, width)
    if x.max() - x.min() + 1 > w or y.max() - y.min() + 1 > h:
        return None
    a = int(np.clip((x.min() + x.max() + 1 - w) // 2, 0, width - w))
    b = int(np.clip((y.min() + y.max() + 1 - h) // 2, 0, height - h))
    require(((a <= x) & (x < a + w) & (b <= y) & (y < b + h)).all(), "Lost material pixels")
    return a, b, (y - b) * w + x - a


def observed(rgb, pos, key, q):
    h, w = rgb.shape[:2]
    y = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).reshape(-1)[pos]
    p = np.percentile(y, [10, 50, 90]).round(1).tolist()
    geo = region(pos, w, h)
    near = neighborhood(rgb, geo, p, q)
    return q, p, key, geo, near


def switch(source, scene):
    """Hold local information fixed and replace all global-derived features."""
    q, p, key, geo, near = source
    updated = list(near)
    # Each neighborhood's "spread" is its median minus the global median.
    for offset in (8, 18, 28):
        updated[offset] += q[2] - scene[2]
    return features(scene, p, key, geo, updated)


def compare_views(image, pos, full, crop):
    width, height = crop
    cut = window(pos, image.shape[1], image.shape[0], crop)
    if cut is None:
        return 1, 0.0, None
    left, top, moved = cut
    frame = image[top : top + height, left : left + width]
    require(
        np.array_equal(image.reshape(-1, 3)[pos], frame.reshape(-1, 3)[moved]), "Changed material RGB"
    )
    q = frame_terms(frame)
    if not valid(q):
        return 2, 0.0, None
    detail = observed(frame, moved, full[2], q)
    require(detail[1] == full[1], "Changed material luminance")
    design = [features(*full), switch(full, q), switch(detail, full[0]), features(*detail)]
    return 3, detail[3][6], design


def collect(archives, d, plan):
    rows = defaultdict(lambda: defaultdict(list))
    for i, (key, view) in enumerate(zip(d["scene"], d["view"], strict=True)):
        rows[key][int(view)].append(i)
    found, _ = find_scenes(archives, "train", train_only=True)
    require(
        len(found) == 822 and set(rows) <= {scene_key(t[-1]) for t in found}, "Unexpected training key"
    )
    shape = (len(d["x"]), len(plan["crops"]))
    state = np.zeros(shape, np.uint8)
    area = np.zeros((shape[0], shape[1] + 1), float)
    records = np.zeros((*shape, 4, d["x"].shape[1]), float)
    cv.setNumThreads(1)
    cameras = images = 0
    with ZipFile(archives / "train.zip") as z:
        for _, split, building, prefix in found:
            key = scene_key(prefix)
            if key not in rows:
                continue
            require(split == "train", "Non-training camera")
            meta = json.loads(z.read(prefix + "meta.json"))
            parts = components(masks(z.read(prefix + "materials_mip2.png"), meta))
            sources, _ = directions(key)
            for j, ids in rows[key].items():
                raw = z.read(prefix + f"dir_{sources[j]}_mip2.jpg")
                image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_REDUCED_COLOR_4)
                rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
                require(
                    list(rgb.shape[:2][::-1]) == plan["original"] == [WIDTH, HEIGHT], "Unexpected image"
                )
                scene = frame_terms(rgb)
                require(valid(scene), "Invalid original scene")
                images += 1
                for i in ids:
                    require(
                        d["building"][i] == building and not state[i].any(), "Repeated or wrong camera"
                    )
                    pos = parts[plan["material"], d["patch"][i]]
                    full = observed(rgb, pos, plan["material"], scene)
                    require(np.array_equal(features(*full), d["x"][i]), "Different source features")
                    area[i, 0] = full[3][6]
                    for k, crop in enumerate(plan["crops"]):
                        state[i, k], area[i, k + 1], design = compare_views(rgb, pos, full, crop)
                        if design is not None:
                            records[i, k] = design
            cameras += 1
            if cameras % 100 == 0:
                print("Framing checks", cameras, "cameras", images, "input lights", flush=True)
    require(cameras == plan["cameras"] and np.all(state > 0), "Missing camera")
    return {"state": state, "area": area, "records": records, "images": images}


def observations(base, archives, d, token, plan):
    path = base / "framing-views.npz"
    receipt = base / "framing-views.json"
    if not receipt.exists():
        require(archives is not None, "Pass --archives to assemble source views")
        tmp = path.with_suffix(".tmp")
        values = collect(archives, d, plan)
        with tmp.open("wb") as out:
            np.savez_compressed(out, **values)
        tmp.replace(path)
        write(receipt, {"plan": LOCK, "source": token, "digest": digest(path)})
        return values
    require(read(receipt) == {"plan": LOCK, "source": token, "digest": digest(path)}, "Changed views")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("state", "area", "records", "images")}


def model_inputs(base, plan):
    paths = {key: (MODELS if key == "loki.json" else base) / key for key in plan["hashes"]}
    require(all(digest(p) == plan["hashes"][k] for k, p in paths.items()), "Different fitted profile")
    tree, net, mix, correction = [
        read(paths[k]) for k in ("loki.json", "candidate.json", "mix.json", "calibration.json")
    ]
    require(net["blend"] == correction["fixed"] == 0.65 and tree["version"] == "1.2.0", "Wrong reference")
    return tree, net, mix, correction, mix_config(base)


def predict_views(views, models):
    tree, net, mixer, correction, mix_plan = models
    predictions = []
    for i in range(0, len(views), 2048):
        batch = views[i : i + 2048]
        x = batch.reshape(-1, batch.shape[-1])
        require(np.isfinite(x).all() and batch.shape[1] == 4, "Malformed comparison")
        old = predict(
            {"x": short(x), "old": np.zeros((len(x), 5, 3)), "use": np.ones(len(x), bool)}, tree
        )
        updated = replay(x, net)
        raw = mix_weight(x, old, updated, mixer, mix_plan)
        weight = profile_weight(raw, x, correction)
        initial = old[:, 2]
        change = updated[:, 2] - initial
        values = np.stack(
            [initial, initial + net["blend"] * change, initial + weight[:, None] * change], axis=1
        )
        require(
            np.all((0 <= values) & (values <= 255)) and (np.diff(values, axis=2) >= 0).all(),
            "Bad highlight interval",
        )
        predictions.append(values.reshape(len(batch), 4, 3, 3))
    return np.concatenate(predictions)


def changes(pred, threshold):
    # For 1.2.0 the only mutable input is the global scene vector.
    require(
        np.array_equal(pred[:, 0, 0], pred[:, 2, 0]) and np.array_equal(pred[:, 1, 0], pred[:, 3, 0]),
        "Control drift",
    )
    before, scene_only, local_only, after = pred[:, :, :, 1].transpose(1, 0, 2)
    movement = after - before
    global_part = ((scene_only - before) + (after - local_only)) / 2
    local_part = ((local_only - before) + (after - scene_only)) / 2
    require(np.allclose(global_part + local_part, movement, atol=1e-9, rtol=0), "Broken attribution")
    endpoints = np.abs(pred[:, 3] - pred[:, 0])[:, :, [0, 2]].mean(axis=2)
    return np.stack(
        [
            np.abs(movement),
            movement,
            endpoints,
            (np.abs(movement) >= threshold) * 100,
            np.abs(global_part),
            np.abs(local_part),
            np.abs(local_only - before),
            np.abs(scene_only - before),
        ],
        axis=2,
    )


def summarize(d, area, measurement, mask):
    if not mask.any():
        return {"observations": 0, "sparse": True}
    _, camera = groups(d["scene"][mask])
    first, ids = groups(np.column_stack([camera, d["patch"][mask]]))
    p = {"camera": camera[first], "building": d["building"][mask][first]}
    values = mean_by(measurement[mask], ids)
    totals, n, eff = buildings(p, values, np.ones(len(first), bool))
    m = totals.mean(axis=0)
    keys = [
        "absoluteShift",
        "signedShift",
        "absoluteEndpointShift",
        "largeShiftPct",
        "sceneContribution",
        "localContribution",
        "cropWithOriginalScene",
        "originalWithCropScene",
    ]
    return {
        "observations": int(mask.sum()),
        "patches": len(first),
        "cameras": n,
        "buildings": len(totals),
        "effectiveCameras": round(float(eff), 6),
        "sparse": n < 20 or len(totals) < 4,
        "medianPatchAreaPct": np.median(area[mask][first], axis=0).round(6).tolist(),
        **{name: m[:, i].round(6).tolist() for i, name in enumerate(keys)},
    }


def evaluate(base, archives=None):
    plan = config(base)
    models = model_inputs(base, plan)
    d, token = source_index(base, plan)
    view = observations(base, archives, d, token, plan)
    state, area = view["state"], view["area"]
    require(
        state.shape == (plan["rows"], 2) and np.isin(state, (1, 2, 3)).all(), "Bad observation status"
    )
    shared = np.all(state == 3, axis=1)
    results = []
    for i, crop in enumerate(plan["crops"]):
        keep = state[:, i] == 3
        x = view["records"][keep, i]
        require(np.array_equal(x[:, 0], d["x"][keep]), "Corrupt full frame")
        require(
            np.array_equal(x[:, :, 6:9], np.repeat(x[:, :1, 6:9], 4, axis=1)), "Changed local quantiles"
        )
        prediction = predict_views(x, models)
        values = np.full((len(keep), 3, 8), np.nan)
        values[keep] = changes(prediction, plan["largeShift"])
        pair_area = area[:, [0, i + 1]]
        increased = keep & (area[:, 0] < 10) & (area[:, i + 1] >= 10) & (area[:, i + 1] <= 80)
        results.append(
            {
                "window": crop,
                "tooLarge": int((state[:, i] == 1).sum()),
                "refusedExposure": int((state[:, i] == 2).sum()),
                "allValid": summarize(d, pair_area, values, keep),
                "shared": summarize(d, pair_area, values, shared),
                "smallToLarge": summarize(d, pair_area, values, increased),
            }
        )
    return {
        "protocol": LOCK,
        "versions": plan["versions"],
        "material": plan["material"],
        "scope": "Training inputs only. Frozen fitted profiles. No target values or held-out scores. Movement, not prediction error.",
        "unit": "Highlight span on the 0-255 scale. Positive signed changes mean a higher prediction after cropping. Large movement at either sign is at least eight. Absolute effects may cancel in the signed sum.",
        "design": "Same observed material pixels and quantiles, no change of light or exposure. Two diagnostics swap scene statistics and local context. Control parity is mandatory.",
        "inputs": {
            "cameras": plan["cameras"],
            "patches": plan["patches"],
            "observations": len(state),
            "decodedImages": int(view["images"]),
        },
        "results": results,
    }


def run(base, archives=None, verify=False):
    result = evaluate(base, archives)
    if verify:
        require(result == read(REPORT), "Packaged crop sensitivity report differs")
        print("Composition study matches the packaged summary")
    else:
        dest = base / "framing-report.json"
        if dest.exists():
            require(result == read(dest), "Refusing to overwrite a different result")
        else:
            write(dest, result)
    for section in result["results"]:
        print(
            section["window"],
            "shared",
            section["shared"]["observations"],
            "absolute",
            section["shared"]["absoluteShift"],
            "original frame",
            section["shared"]["cropWithOriginalScene"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument(
        "--archives", type=Path, help="Path to the original MIT train.zip directory for the first run"
    )
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.base, args.archives, args.verify)
