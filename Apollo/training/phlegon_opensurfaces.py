"""Local-only OpenSurfaces study. Read the official JSON archive without extracting files."""

import hashlib
import io
import json
import re
import zipfile
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

# Unambiguous matches only. Omit laminate, granite/marble, plaster,
# unpainted wallboard, and other categories with different definitions.
CROSSWALK = {
    "Brick": "brick",
    "Cardboard": "cardboard",
    "Carpet/rug": "carpet",
    "Ceramic": "ceramic",
    "Chalkboard/blackboard": "blackboard",
    "Concrete": "concrete",
    "Cork/corkboard": "cork",
    "Fabric/cloth": "fabric",
    "Foliage": "foliage",
    "Food": "food",
    "Fur": "fur",
    "Glass": "glass",
    "Leather": "leather",
    "Metal": "metal",
    "Mirror": "mirror",
    "Paper/tissue": "paper",
    "Paper towel/tissue": "paper",
    "Plastic - clear": "clearPlastic",
    "Plastic - opaque": "plastic",
    "Rubber/latex": "rubber",
    "Stone": "stone",
    "Tile": "tile",
    "Wallpaper": "wallpaper",
    "Water": "water",
    "Wax": "wax",
    "Wicker": "wicker",
    "Wood": "wood",
    "Wood - natural color": "wood",
}
SEED = "OysterLightLab/Phlegon/OpenSurfaces/v2/"


def rank(key):
    return hashlib.sha256((SEED + str(key)).encode()).hexdigest()


def objects(z, table):
    """Stream one record at a time from a potentially multi-gigabyte JSON array."""
    decoder = json.JSONDecoder()
    with io.TextIOWrapper(
        z.open("opensurfaces/" + table + ".json"), encoding="utf-8"
    ) as fp:
        buffer = fp.read(2 << 20).lstrip()
        if not buffer.startswith("["):
            raise ValueError("Expected a JSON array")
        k = 1
        while True:
            m = re.compile(r"[\s,]*").match(buffer, k)
            k = m.end()
            if k < len(buffer) and buffer[k] == "]":
                return
            try:
                item, k = decoder.raw_decode(buffer, k)
            except json.JSONDecodeError:
                more = fp.read(2 << 20)
                if not more or len(buffer) - k > 32 << 20:
                    raise
                buffer = buffer[k:] + more
                k = 0
                continue
            yield item["pk"], item["fields"]


def collect(archive):
    with zipfile.ZipFile(archive) as z:
        labels = {
            k: CROSSWALK.get(v["name"]) for k, v in objects(z, "shapes.shapesubstance")
        }
        # Local copy of attribution and licence data, never added to Git.
        licences = {
            k: v
            for k, v in objects(z, "licenses.license")
            if v["creative_commons"]
            and not v["cc_no_deriv"]
            and not v["cc_noncommercial"]
        }
        authors = {k: v["username"] for k, v in objects(z, "photos.flickruser")}
        images = {}
        for k, v in objects(z, "photos.photo"):
            if v.get("license") not in licences or v.get("flickr_user") not in authors:
                continue
            if any(
                v[t]
                for t in (
                    "special",
                    "inappropriate",
                    "stylized",
                    "nonperspective",
                    "rotated",
                )
            ):
                continue
            if v["num_shapes"] < 1 or not 0.45 < float(v["aspect_ratio"]) < 2.2:
                continue
            if not re.fullmatch(
                r"photos/[^/\\?#\x00-\x1f]+\.(?:jpg|JPG|jpeg)", v["image_orig"]
            ):
                continue
            author = v["flickr_user"]
            split = int(rank("author/" + str(author))[:8], 16) % 100
            images[k] = {
                "id": k,
                "uid": author,
                "author": authors[author],
                "original": v["image_orig"],
                "license": licences[v["license"]]["url"],
                "flickr": v["flickr_id"],
                "split": "train" if split < 55 else ("dev" if split < 75 else "audit"),
                "scene": v["scene_category"],
                "shapes": [],
            }
        print(len(images), "eligible photographs", flush=True)
        for k, v in objects(z, "shapes.materialshape"):
            p = v["photo"]
            if p not in images or v["invalid"] or not v["high_quality"] or v["special"]:
                continue
            key = labels.get(v["substance"])
            if not key or v["area"] < 0.0008 or not v["vertices"] or not v["triangles"]:
                continue
            images[p]["shapes"].append(
                {
                    "key": key,
                    "area": v["area"],
                    "vertices": v["vertices"],
                    "triangles": v["triangles"],
                }
            )
    return [v for v in images.values() if v["shapes"]]


def index(archive, output, cap):
    rows = collect(archive)
    result = []
    for split in ["train", "dev", "audit"]:
        candidates = [p for p in rows if p["split"] == split]
        author_count = Counter()
        selected = []
        # Choose a mix of multi-material scenes and varied lighting. Ranking uses
        # labels and author IDs only, never a prediction or downstream metric.
        for p in sorted(
            candidates,
            key=lambda p: (
                -min(4, len({x["key"] for x in p["shapes"]})),
                rank(p["id"]),
            ),
        ):
            if author_count[p["uid"]] >= 3:
                continue
            author_count[p["uid"]] += 1
            selected.append(p)
            if len(selected) >= cap[split]:
                break
        print(
            split,
            len(candidates),
            len(selected),
            len(author_count),
            sum(len(c["shapes"]) for c in selected),
            flush=True,
        )
        result += selected
    with output.open("w", encoding="utf8") as fp:
        for item in result:
            print(json.dumps(item, ensure_ascii=True, separators=(",", ":")), file=fp)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    index(a.archive, a.output, {"train": 700, "dev": 240, "audit": 400})
