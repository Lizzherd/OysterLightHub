"""Independent VLM hand-mask pilot. Local RGB/mask input, no output imagery.

Use a complete Kaggle V1 archive or local contiguous chunks from the same
public archive. Require the exact central directory, CRC-checked RGB frames
and a corresponding mask for every pilot entry. No incomplete volunteers.
"""

import argparse
import hashlib
import io
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import pyrois_occ_cos as co
import pyrois_occ_fit as fit
from pyrois_guard_data import data

HERE = Path(__file__).resolve().parent
PLAN = HERE / "pyrois_occ_hof_plan.json"
LOCK = "11e08a5fb5837276ef8784e79b68280446025f22053b9a3277cabe754f32d745"
BLOCK = 24 * 1024**2
CONFIG = fit.read(PLAN)
VERSION = CONFIG["version"]


class Chunk(io.RawIOBase):
    """Read only exact local byte ranges, without unpacking archive paths."""

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.cursor = 0
        self.length = CONFIG["archiveBytes"]
        self.whole = (folder / "archive.zip").exists()
        if self.whole and (folder / "archive.zip").stat().st_size != self.length:
            raise ValueError("Incomplete archive")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.cursor

    def seek(self, offset, whence=0):
        new = (0, self.cursor, self.length)[whence] + offset
        if new < 0:
            raise OSError("Invalid position")
        self.cursor = new
        return new

    def path(self, start):
        return self.folder / ("archive.zip" if self.whole else f"data-{start}")

    def available(self, n):
        if self.whole:
            return True
        start = (n // BLOCK) * BLOCK
        path = self.path(start)
        return path.exists() and path.stat().st_size == min(BLOCK, self.length - start)

    def read(self, n=-1):
        end = self.length if n < 0 else min(self.length, self.cursor + n)
        ans = bytearray()
        while self.cursor < end:
            start = 0 if self.whole else self.cursor // BLOCK * BLOCK
            limit = end if self.whole else min(end, start + BLOCK)
            if not self.available(self.cursor):
                raise FileNotFoundError("Local archive range pending")
            with self.path(start).open("rb") as payload:
                payload.seek(self.cursor - start)
                raw = payload.read(limit - self.cursor)
                if len(raw) != limit - self.cursor:
                    raise ValueError("Archive truncated")
                ans.extend(raw)
                self.cursor = limit
        return bytes(ans)


def paired(folder):
    if fit.digest(PLAN) != LOCK:
        raise ValueError("Different protocol")
    blob = Chunk(folder)
    blob.seek(CONFIG["centralOffset"])
    if hashlib.sha256(blob.read()).hexdigest() != CONFIG["centralToEndSHA256"]:
        raise ValueError("Different source")
    archive = ZipFile(blob)
    entries = defaultdict(dict)
    persons = set()
    for member in archive.infolist():
        part = Path(member.filename)
        check = re.fullmatch(r"(\d{2})_([A-Za-z0-9]+)_([12])_frame_\d+", part.stem)
        if (
            not check
            or not 0 < member.file_size < 1500000
            or part.suffix not in (".jpg", ".png")
            or part.suffix in entries[part.stem]
        ):
            raise ValueError("Unexpected archive")
        entries[part.stem][part.suffix] = member
        persons.add((int(check.group(1)), check.group(2)))
    if len(persons) != 42 or {i for i, _ in persons} != set(range(1, 43)):
        raise ValueError("Mismatched volunteer numbers")
    if len(entries) != 4385 or any(set(v) != {".jpg", ".png"} for v in entries.values()):
        raise ValueError("Expected 4385 paired images")
    return archive, blob, entries


def assignment(number):
    if not 1 <= number <= 42:
        raise ValueError("Invalid participant")
    if number > 20:
        return "extension"
    rank = sorted(range(1, 21), key=lambda n: data.digest((CONFIG["seed"] + "/" + str(n)).encode()))
    i = rank.index(number)
    return "train" if i < 11 else ("validation" if i < 15 else "test")


def part(mask, det):
    """Proxy for core overlap. Exclude near misses instead of relabelling."""
    if mask.shape != (1080, 1920) or mask.dtype != np.uint8:
        raise ValueError("Invalid hand mask")
    core = cv.resize(mask, (1024, 576), interpolation=cv.INTER_NEAREST_EXACT)
    cx, cy, w, h, _ = det
    y, x = np.ogrid[:576, :1024]
    region = ((x + 0.5 - cx) / (0.39 * w)) ** 2 + ((y + 0.5 - cy - 0.04 * h) / (0.42 * h)) ** 2 <= 1
    if int(region.sum()) < 20:
        raise ValueError("Empty reference footprint")
    overlap = float(np.count_nonzero(core[region]) / region.sum())
    return (1 if overlap >= 0.05 else (0 if overlap < 0.005 else None)), overlap


def build(root):
    work = root / "pyrois-lab" / fit.DIR / "vlm"
    folder = work / "inputs"
    folder.mkdir(exist_ok=True)
    bundle, blob, items = paired(work)
    cfg = {"plan": LOCK, "code": fit.digest(Path(__file__)), "cos": fit.digest(Path(co.__file__))}
    config = folder / "settings.json"
    if config.exists() and data.read(config) != cfg:
        raise ValueError("Preparation changed")
    data.write(config, cfg)
    cv.setNumThreads(1)
    co.inference.THREADS = 1
    net = co.inference.Models(adapters=False)
    processed = 0
    for i, (name, members) in enumerate(sorted(items.items())):
        output = folder / f"input-{i:04d}.json"
        if output.exists():
            continue
        m = members[".jpg"]
        if not blob.available(m.header_offset) or not blob.available(
            m.header_offset + m.compress_size + 128
        ):
            continue
        try:
            raw = bundle.read(m)
            mask = bundle.read(members[".png"])
        except FileNotFoundError:
            continue
        person = int(name[:2])
        record = {
            "person": person,
            "session": int(name.split("_")[2]),
            "index": i,
            "part": assignment(person),
            "sha": data.digest(raw),
            "mask": data.digest(mask),
        }
        frame = data.image(raw, cv.IMREAD_COLOR)
        if frame.shape != (1080, 1920, 3):
            raise ValueError("Invalid frame")
        rgb = cv.cvtColor(
            cv.resize(frame, (1024, 576), interpolation=cv.INTER_AREA), cv.COLOR_BGR2RGB
        )
        state, det, square = co.detect(net, rgb)
        record["state"] = state
        if state == "single":
            label = data.image(mask, cv.IMREAD_UNCHANGED)
            if label.ndim == 3:
                label = np.max(label[:, :, :3], axis=-1)
            if label.shape != frame.shape[:2] or label.dtype != np.uint8:
                raise ValueError("Mask and image mismatch")
            code, overlap = part(label, det)
            if not np.count_nonzero(label):
                record["state"] = "emptyMask"
            elif code is None:
                record["state"] = "ambiguous"
            else:
                card = co.resize(square)
                fine = cv.imencode(".png", card[:, :, ::-1])[1].tobytes()
                filename = f"inputs/card-{i:04d}.png"
                (work / filename).write_bytes(fine)
                record.update(label=code, fraction=overlap, file=filename, digest=data.digest(fine))
        data.write(output, record)
        processed += 1
        if processed % 300 == 0:
            print("Locally prepared", processed, flush=True)
    bundle.close()
    print("New frames", processed, "ready", len(list(folder.glob("input-*.json"))), flush=True)


def split(root, extension=False):
    work = root / "pyrois-lab" / fit.DIR / "vlm"
    bundle, _, paired_items = paired(work)
    bundle.close()
    name = "extension" if extension else "pilot"
    out = work / (name + ".json")
    if out.exists():
        raise ValueError("Already frozen")
    if data.read(work / "inputs/settings.json")["code"] != fit.digest(Path(__file__)):
        raise ValueError("Changed input implementation")
    reserved = set()
    if extension:
        reserved = {r["sha"] for r in data.read(work / "pilot.json")["rows"]}
    total = Counter()
    counts = defaultdict(Counter)
    participants = defaultdict(set)
    sessions = defaultdict(set)
    chosen = []
    for i, k in enumerate(sorted(paired_items)):
        n = int(k[:2])
        if (n > 20) != extension:
            continue
        record = data.read(work / "inputs" / f"input-{i:04d}.json")
        if record["index"] != i or record["person"] != n or record["part"] != assignment(n):
            raise ValueError("Different subject split")
        g = record["part"]
        total[g] += 1
        participants[g].add(n)
        sessions[g].add((n, record["session"]))
        if record["sha"] in reserved:
            counts[g]["duplicate"] += 1
            continue
        reserved.add(record["sha"])
        if record["state"] != "single":
            counts[g][record["state"]] += 1
            continue
        counts[g]["positive" if record["label"] else "negative"] += 1
        chosen.append(record)
    for g, p in participants.items():
        if len(p) * 2 != len(sessions[g]):
            raise ValueError("Missing paired sessions")
    summary = {
        g: {
            "participants": len(participants[g]),
            "sessions": len(sessions[g]),
            "images": n,
            "counts": dict(counts[g]),
        }
        for g, n in total.items()
    }
    report = {"plan": LOCK, "script": fit.digest(Path(__file__)), "split": summary, "rows": chosen}
    data.write(out, report)
    print(name, summary, fit.digest(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["prepare", "pilot", "extension"])
    args = parser.parse_args()
    if args.phase == "prepare":
        build(args.root)
    else:
        split(args.root, args.phase == "extension")
