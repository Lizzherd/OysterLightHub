"""Frozen Phlegon stress test at fixed locations across all 25 real MIT lights.

Use the first deterministic interior sample in each test scene for every light.
Report the 23 unselected light views per scene separately from the cached pair.
This check is on the DMS46 grid before application-specific indoor filtering.
No training or editing of the candidate is permitted by this script.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from phlegon_audit import accepted, ece, quality, ranking
from phlegon_audit_views import (
    HEIGHT,
    WIDTH,
    check,
    encode,
    frame,
    infer,
    np,
    ph,
    population,
    torch,
)


def predict(model, device, image, pos):
    source = infer.tensor(image, (WIDTH, HEIGHT), infer.cv.INTER_LANCZOS4)
    index = torch.as_tensor(pos, device=device, dtype=torch.long)
    with torch.inference_mode():
        entered = torch.from_numpy(source).to(device)
        dense = model.decoder(model.encoder(entered), HEIGHT, WIDTH)[0]
        at = dense.flatten(1).index_select(1, index).T
        raw, labels = at.softmax(1).max(1)
        ids = (labels + 1).to(torch.uint8).cpu().numpy()
        p = raw.cpu().numpy()
    check(np.isfinite(p).all(), "Nonfinite scores")
    q = ph.calibrate(ids, p)
    check(np.array_equal(p[~accepted(ids, p)], q[~accepted(ids, p)]), "Protected pixel adjusted")
    return ids, p, q


def quick(ids, p, q, target):
    m = accepted(ids, p)
    y = ids[m] == target[m]
    return quality(p[m], q[m], y)


def summarize(ids, p, q, target, views):
    use = np.broadcast_to(views[:, :, None], ids.shape)
    mask = use & accepted(ids, p)
    correct = ids == target
    result = quality(p[mask], q[mask], correct[mask])
    result.update(
        views=int(views.sum()),
        sampledPixels=int(use.sum()),
        rawECE=ece(p[mask], correct[mask], 15),
        newECE=ece(q[mask], correct[mask], 15),
        threshold80=ranking(p[mask], q[mask], correct[mask], 0.80),
    )
    raw = ((p.astype(float) - correct) ** 2 * mask).sum((1, 2))
    new = ((q.astype(float) - correct) ** 2 * mask).sum((1, 2))
    indices = np.random.default_rng(743).integers(0, len(raw), (2000, len(raw)))
    result["improvedScenes"] = int((raw > new).sum())
    result["bootstrap95"] = np.percentile(
        1 - new[indices].sum(1) / raw[indices].sum(1), [2.5, 97.5]
    ).tolist()
    result["byMaterial"] = {}
    for item in json.loads(ph.ASSET.read_text("utf8"))["classes"]:
        group = mask & (ids == item["id"])
        if group.any():
            result["byMaterial"][item["key"]] = {
                **quality(p[group], q[group], correct[group]),
                "scenes": int(group.any((1, 2)).sum()),
                "uniqueLocations": int(group.any(1).sum()),
            }
    return result


def evaluate(test, cache, model, device):
    initial = list(population(test, cache))
    check(len(initial) == 60, "Expected 30 MIT test scenes")
    assigned = np.empty((30, 25, 1536), np.uint8)
    p = np.empty(assigned.shape, np.float32)
    q = np.empty_like(p)
    target = np.empty((30, 1536), np.uint8)
    cached = np.zeros((30, 25), bool)
    for i, (one, two) in enumerate(zip(initial[::2], initial[1::2], strict=True)):
        check(one["key"] == two["key"] and one["view"] == 0, "Pair mismatch")
        for rec in (one, two):
            number = int(rec["path"].rsplit("/", 1)[-1].split("_")[1])
            cached[i, number] = True
        target[i] = one["target"]
        prefix = one["path"].rsplit("/", 1)[0]
        for j in range(25):
            rgb = frame(test, dict(path=f"{prefix}/dir_{j}_mip2.jpg"))
            assigned[i, j], p[i, j], q[i, j] = predict(model, device, rgb, one["pos"])
        if (i + 1) % 5 == 0:
            print("MIT fixed-position light sweep", i + 1, "of 30 scenes", flush=True)
    check(np.all(cached.sum(1) == 2), "Light selection mismatch")
    target = np.broadcast_to(target[:, None, :], assigned.shape)
    extra = ~cached
    result = summarize(assigned, p, q, target, extra)
    scene_ids = assigned[extra].reshape(30, 23, -1)
    valid = accepted(scene_ids, p[extra].reshape(30, 23, -1))
    winners = np.where(valid, scene_ids, 0)
    result["fixedLocations"] = int(winners.shape[0] * winners.shape[2])
    result["alwaysAccepted"] = int(valid.all(1).sum())
    result["stableAcceptedLabel"] = int(((winners.min(1) == winners.max(1)) & valid.all(1)).sum())
    result["byDirection"] = {}
    for j in range(25):
        group = extra[:, j]
        n = int(group.sum())
        if not n:
            continue
        row = quick(assigned[group, j], p[group, j], q[group, j], target[group, j])
        result["byDirection"][str(j)] = {**row, "scenes": n}
    return dict(unselected=result, referencePairSameLocations=summarize(assigned, p, q, target, cached))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.job.mkdir(parents=True, exist_ok=True)
    check(ph.available(), "Missing verified adapter")
    check(torch.cuda.is_available() or args.device == "cpu", "CUDA unavailable")
    model = torch.jit.load(str(infer.model_path("material")), map_location=args.device).eval()
    with ZipFile(args.root / "realIllumination" / "test.zip") as test:
        report = evaluate(test, args.root / "dms-pixels", model, args.device)
    report.update(
        scope="DMS46 grid, held-out light directions, post hoc only",
        format="OysterLightLab/Apollo/PhlegonLightSweep/1",
        device=args.device,
        torch=str(torch.__version__),
        adapterSha256=sha256(ph.ASSET.read_bytes()).hexdigest(),
    )
    (args.job / "phlegon_audit_lights.json").write_bytes(encode(report))
    print({k: v for k, v in report["unselected"].items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
