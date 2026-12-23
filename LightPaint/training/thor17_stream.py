"""Stream selected official Open Images rows into a private supplemental roster.

The reader uses at most 32 MiB ranges, pins each to its official ETag, and
retains only matches and a small trailing fragment for interruption recovery.
No public image data are saved by this command. No account session is used.
"""

import argparse
import base64
import csv
import json
import os
import re
import subprocess
from collections import Counter
from hashlib import sha256
from io import StringIO
from pathlib import Path

from thor17_data import HERE, PLAN, guard, office, old, require

TRANSFER = "226bf5f1934d28a2c63b81b24b74529e927e29a9fd057ae4537056690e7ea865"
CONFIG = old.load(HERE / "thor17_transfer_plan.json")
require(old.sha(CONFIG) == TRANSFER and CONFIG["parent"] == PLAN, "Different transfer registration")
GCS = "https://storage.googleapis.com/openimages/"
LICENSE = "https://creativecommons.org/licenses/by/2.0/"
BLOCK = 32 * 1024**2
MATCH = re.compile(rb"(?m)^([0-9a-f]{16}),[^,\r\n]+,/m/014ht3,1(?:\.0)?\r?$")
INFO = re.compile(rb"(?m)^([0-9a-f]{16}),train,")
UNSAFE = re.compile(
    r"\b(?:kid|kids|boy|girl|children|child|baby|toddler|teen|teenager|youth|schoolgirl|schoolboy|sexy|nude|naked|lingerie|swimsuit|bikini|fetish|nsfw|erotic)\b",
    re.IGNORECASE,
)


def read_block(name, offset, size=BLOCK):
    obj, length, etag = CONFIG["sources"][name]
    require(0 < size <= BLOCK, "Invalid transfer chunk")
    end = min(offset + size, length)
    result = subprocess.run(
        [
            "curl.exe" if os.name == "nt" else "curl",
            "--disable",
            "--silent",
            "--show-error",
            "--fail",
            "--proto",
            "=https",
            "--connect-timeout",
            "15",
            "--max-time",
            "240",
            "--header",
            f'If-Match: "{etag}"',
            "--range",
            f"{offset}-{end - 1}",
            "--max-filesize",
            str(end - offset),
            "--write-out",
            "%{http_code}",
            GCS + obj,
        ],
        check=False,
        capture_output=True,
        timeout=250,
    )
    require(
        result.returncode == 0
        and result.stdout[-3:] == b"206"
        and len(result.stdout) == end - offset + 3,
        f"Stopped at byte {offset}. CURL {result.returncode}. Retry only on a transient network error.",
    )
    return result.stdout[:-3]


def completed(blob, final=False):
    if final:
        return blob, b""
    edge = blob.rfind(b"\n")
    if edge < 0:
        return b"", blob
    start = blob.rfind(b"\n", 0, edge) + 1
    key = blob[start : start + 17]
    require(re.match(rb"^[0-9a-f]{16},", key), "Non-standard stream record")
    while start > 0:
        prev = blob.rfind(b"\n", 0, start - 1) + 1
        if not blob.startswith(key, prev):
            break
        start = prev
    return blob[:start], blob[start:]


def positives(blob):
    """Require an explicit human-verified positive."""
    out = {}
    for match in MATCH.finditer(blob):
        key = match.group(1)
        i = match.start()
        while i > 0:
            j = blob.rfind(b"\n", 0, i - 1) + 1
            if not blob.startswith(key + b",", j):
                break
            i = j
        labels = set()
        while blob.startswith(key + b",", i):
            end = blob.find(b"\n", i)
            if end < 0:
                end = len(blob)
            row = blob[i:end].rstrip(b"\r").split(b",")
            require(len(row) == 4, "Invalid label row")
            if row[3] in (b"1", b"1.0"):
                labels.add(row[2].decode("ascii"))
            i = end + 1
        if (
            set(CONFIG["required"]) <= labels
            and set(CONFIG["possibleHuman"]) & labels
            and not set(CONFIG["rejected"]) & labels
        ):
            out[key.decode("ascii")] = int(bool(set(CONFIG["urban"]) & labels))
    return out


def license_rows(blob, approved):
    hits = {}
    for m in INFO.finditer(blob):
        if m.group(1) not in approved:
            continue
        end = blob.find(b"\n", m.start())
        line = blob[m.start() : None if end < 0 else end].decode("utf8", errors="replace")
        row = next(csv.reader(StringIO(line)))
        if len(row) != 12 or row[4] != LICENSE or not all(row[i].strip() for i in [2, 3, 5, 6]):
            continue
        if row[11] not in ("", "0", "0.0") or UNSAFE.search(row[7]):
            continue
        if "flickr.com" not in row[3] or "flickr.com" not in row[5]:
            continue
        hits[row[0]] = dict(
            id=row[0],
            original=row[2],
            page=row[3],
            terms=row[4],
            credit=row[6],
            profile=row[5],
            title=row[7],
            urban=bool(approved[m.group(1)]),
        )
    return hits


def stage(folder, name, labels=None, *, size=BLOCK):
    path = folder / (name + "-stream.json")
    cfg = CONFIG["sources"][name]
    approved = {k.encode("ascii"): v for k, v in (labels or {}).items()}
    prior = old.sha(labels) if labels is not None else None
    if path.exists():
        state = old.load(path)
        require(
            state["plan"] == TRANSFER and state["source"] == cfg and state["prior"] == prior,
            "Cannot resume a different source",
        )
    else:
        state = dict(plan=TRANSFER, source=cfg, offset=0, tail="", hits={}, blocks=[], prior=prior)
    while state["offset"] < cfg[1]:
        guard()
        chunk = read_block(name, state["offset"], size)
        state["offset"] += len(chunk)
        state["blocks"].append(sha256(chunk).hexdigest())
        blob, tail = completed(base64.b64decode(state["tail"]) + chunk, state["offset"] == cfg[1])
        require(len(tail) < 1024**2, "Unexpected source row size")
        hits = positives(blob) if name == "labels" else license_rows(blob, approved)
        require(not set(hits) & set(state["hits"]), "Repeated source row")
        state["hits"].update(hits)
        state["tail"] = base64.b64encode(tail).decode("ascii")
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(state, ensure_ascii=False, separators=(",", ":")), "utf8")
        tmp.replace(path)
        del blob, chunk
        if len(state["blocks"]) % 10 == 1 or state["offset"] == cfg[1]:
            print("Open Images", name, len(state["blocks"]), "matches", len(state["hits"]), flush=True)
    require(not state["tail"] and state["offset"] == cfg[1], "Incomplete scan")
    return state["hits"]


def run(root, size=BLOCK):
    folder = office(root) / "transfer"
    folder.mkdir(parents=True, exist_ok=True)
    require(not (office(root) / "selection.json").exists(), "Candidate already locked")
    labels = stage(folder, "labels", size=size)
    rows = stage(folder, "metadata", labels, size=size)
    order = sorted(rows.values(), key=lambda x: (not x["urban"], sha256(x["id"].encode()).hexdigest()))
    credits = Counter()
    selected = []
    for row in order:
        if credits[row["profile"]] >= 4:
            continue
        credits[row["profile"]] += 1
        selected.append(row)
        if len(selected) == 640:
            break
    record = dict(
        plan=TRANSFER,
        images=selected,
        stats=dict(
            labels=len(labels),
            credited=len(rows),
            authors=len(credits),
            selected=len(selected),
            urban=sum(x["urban"] for x in selected),
        ),
    )
    path = folder / "source.json"
    if path.exists():
        require(old.load(path) == record, "Changed transfer source")
    else:
        old.write(path, record)
    print("Supplement", record["stats"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--block-mib", type=int, choices=[1, 4, 8, 16, 32], default=32)
    args = cli.parse_args()
    run(args.root, args.block_mib * 1024**2)
