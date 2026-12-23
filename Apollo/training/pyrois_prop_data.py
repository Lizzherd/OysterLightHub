"""Private RGB-only screening for Pyrois' isolated opaque-prop study.

Read only the approved public research archive. No identity extraction,
personal photos, external requests, facial masks or luma targets are used.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import pyrois_guard_data as guard
from pyrois_guard_data import cos, data, digest, inference

P = Path(__file__).with_name("pyrois_prop_plan.json")
PROTOCOL = "5300d2e71c592d399d867dc394fbcd14e5f3960f0d1f3e2efcf157f97e05400b"
CFG = data.read(P)
DIR = "prop-screen-2"
RESERVE = ("author", "work", "id", "bytesHash")


def checked(path, sha):
    if digest(path) != sha:
        raise ValueError("Manifest has changed")
    return [json.loads(s) for s in path.read_text("utf8").splitlines() if s]


def eligible(root):
    if digest(P) != PROTOCOL or guard.LOCK != CFG["protocol"]:
        raise ValueError("Unexpected object protocol")
    pool = CFG["pool"]
    rows = checked(root / (pool + ".ndjson"), CFG["manifest"])
    obs = checked(root / (pool + "-obs.ndjson"), CFG["observations"])
    seen = {k: set() for k in RESERVE}
    dhash = set()
    for f, code in [
        (p + "-obs", h) for p, h in zip(CFG["prior"], CFG["exclude"], strict=True)
    ] + list(CFG["reserved"].items()):
        for r in checked(root / (f + ".ndjson"), code):
            for k, values in seen.items():
                values.add(r[k])
            dhash.update(int(r[k], 16) for k in ["hash", "mirror"])
    pending = []
    stats = Counter()
    for i, (r, v) in enumerate(zip(rows, obs, strict=True)):
        if any(r.get(k) != v.get(k) for k in ("id", "source", "author", "work")):
            raise ValueError("Mismatched observations")
        if (
            r["source"] != "mys"
            or not r["singleFrameChecked"]
            or "crop" in r
            or r["interest"] < 18
            or (r.get("views") or 0) < 200
        ):
            stats["ineligible"] += 1
            continue
        if any(v[k] in seen[k] for k in RESERVE):
            stats["reserved"] += 1
            continue
        rank = data.digest((CFG["seed"] + "/" + r["id"]).encode())
        pending.append((rank, i))
    # Prefer author overlap checks over reconstructing identities. dHash tests
    # both original and mirrored images against previous and retained sources.
    index = Counter()
    records = []
    for rank, i in sorted(pending):
        r, v = rows[i], obs[i]
        a, b = (int(v[k], 16) for k in ("hash", "mirror"))
        if any((a ^ u).bit_count() <= 5 or (b ^ u).bit_count() <= 5 for u in dhash):
            stats["near"] += 1
            continue
        if v["bytesHash"] in seen["bytesHash"]:
            stats["identical"] += 1
            continue
        dhash.update((a, b))
        seen["bytesHash"].add(v["bytesHash"])
        img = (root / r["file"]).resolve()
        if not img.is_relative_to(root.resolve()):
            raise ValueError("Image outside archive")
        tier = index[r["work"]] // 2
        index[r["work"]] += 1
        records.append(
            (
                tier,
                rank,
                {"file": img, "author": r["author"], "work": r["work"], "sha": v["bytesHash"]},
            )
        )
    eligible = [r for _, _, r in sorted(records)]
    return eligible, {"source": len(rows), "eligible": len(eligible), "excluded": dict(stats)}


def load(row):
    if data.sha(row["file"]) != row["sha"]:
        raise ValueError("Image mismatch")
    return cos.photo(row)


def prepare(root):
    where = root / "pyrois-lab" / DIR
    where.mkdir(exist_ok=True)
    completed = where / "screen.json"
    if completed.exists():
        raise ValueError("Screen already complete")
    model = inference.Models(adapters=False)
    rows, stats = eligible(root)
    result = []
    skipped = Counter()
    print(stats, flush=True)
    for i, source in enumerate(rows):
        if len(result) >= CFG["max"]:
            break
        pos = where / f"screen-{i:04d}.json"
        if not pos.is_file():
            rgb = load(source)
            det = model.faces(rgb)
            if not det or det[0][2] < 48:
                sample = {"reason": "absent" if not det else "small"}
            else:
                square = cos.crop(rgb, det[0])[0]
                card = cv.resize(
                    square,
                    (192, 192),
                    interpolation=cv.INTER_AREA if len(square) >= 192 else cv.INTER_LINEAR,
                )
                code = cv.imencode(".png", card[:, :, ::-1])[1].tobytes()
                (where / f"card-{len(result):04d}.png").write_bytes(code)
                sample = {
                    "det": list(det[0]),
                    "sha": data.digest(square.tobytes()),
                    "idx": i,
                    "card": len(result),
                    "digest": data.digest(code),
                }
            data.write(pos, {"protocol": PROTOCOL, "source": source["sha"], "result": sample})
        row = data.read(pos)
        if row["source"] != source["sha"] or row["protocol"] != PROTOCOL:
            raise ValueError("Cache mismatch")
        sample = row["result"]
        if sample.get("reason"):
            skipped[sample["reason"]] += 1
        else:
            if sample["card"] != len(result):
                raise ValueError("Wrong RGB view")
            result.append(sample)
        if not (i + 1) % 250:
            print("screened", i + 1, "cards", len(result), flush=True)
    data.write(
        completed,
        {"protocol": PROTOCOL, "records": result, "stats": stats, "omitted": dict(skipped)},
    )
    print("complete", len(result), dict(skipped), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
