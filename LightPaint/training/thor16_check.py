"""Recheck sealed identities against old public studies without opening any light targets."""

import argparse
from pathlib import Path

from thor16_data import FUTURE, PLAN, digest, old, private, require, verify

# isort: split
from thor14_index import previous

SUPPLEMENT = "6ed77b0eccb059656016cbdaac532f6871bacc0237fd8f994ba9dd7e1ae8358b"
PROOF = "3ef987b9636c2d453dc9529f32f04c0cae7ab8ebc130d99189825ce076c61161"


def rows(folder):
    meta = old.load(folder / "status.json")
    data = list(old.records(folder / "identity.ndjson"))
    require(
        meta["sha"] == digest(folder / "global.ndjson") and len(data) == meta["retained"],
        "Incorrect publication manifest",
    )
    return data


def check(root):
    verify(root)
    job = root / "thor15"
    folder = private(root)
    future = old.load(folder / "future.json")
    require(old.sha(future) == FUTURE and future["plan"] == PLAN, "Prospective holdout changed")
    prior, pop = previous(root)
    participants = set()
    for path in sorted((job / "prospective").glob("odin-*/identity.ndjson")):
        participants.update(x["author"] for x in rows(path.parent))
    extra = job / "supplement" / "extra-a"
    require(digest(extra / "global.ndjson") == SUPPLEMENT, "Reserved supplemental set changed")
    participants.update(x["author"] for x in rows(extra))
    required = {k["image"]["id"]: k for k in future["frames"]}
    found = set()
    publishers = set()
    for group in future["parts"]:
        for case in rows(job / "prospective" / group):
            uid = case["id"]
            require(
                uid in required and uid not in found and case["author"] not in participants,
                "Other-study overlap",
            )
            expected = required[uid]
            require(
                case["author"] == expected["image"]["author"]
                and case["work"] == expected["image"]["work"]
                and case["bytesHash"] == expected["digest"] == digest(root / case["file"]),
                "Portrait source changed",
            )
            signature = (case["bytesHash"], "", int(case["hash"], 16), int(case["mirror"], 16))
            require(not prior.contains(signature), "Previously used picture or mirror")
            prior.add(signature)
            publishers.add(case["author"])
            found.add(uid)
    require(
        found == set(required) and len(publishers) == future["summary"]["groups"],
        "Missing prospective photo",
    )
    report = dict(
        plan=PLAN,
        prospective=FUTURE,
        photos=len(found),
        publishers=len(publishers),
        otherAccountsChecked=len(participants),
        historical=pop,
    )
    require(old.sha(report) == PROOF, "Source identity proof changed")
    target = folder / "identity-check.json"
    old.write(target, report)
    print(
        "Publisher and image checks",
        len(found),
        len(publishers),
        pop["excludedADE"],
        pop["excludedOI"],
        pop["priorBenchmarks"],
        old.sha(report),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    check(cli.parse_args().root)
