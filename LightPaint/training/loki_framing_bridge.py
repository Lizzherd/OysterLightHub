"""Check shared overview coordinates from Apollo mask fusion through Loki.

Uses synthetic grayscale data, the installed CPU-only Apollo dependencies
and Node. No inference session, image files, network or Photoshop required.
"""

import base64
import json
import os
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Apollo"))
os.environ["OYSTER_APOLLO_DEVICE"] = "cpu"
from inference import cv, np
from labels import MATERIAL_KEYS
from regions import Map
from tile_fusion import Atlas, decode_report, pack, update_report


def fixture():
    h, w = 120, 180
    y, x = np.indices((h, w))
    gray = np.floor(20 + 0.9 * x + 0.45 * y).astype(np.uint8)
    image = np.repeat(gray[:, :, None], 3, axis=2)
    ceiling = y < 30
    wall = ~ceiling
    plastic = MATERIAL_KEYS.index("plastic")
    first = wall & (x >= 22) & (x < 58) & (y >= 48) & (y < 84)
    material = (first * plastic).astype(np.uint8)
    model = Map(image, material, np.full((h, w), 0.9, np.float32))
    model.add("墙面", wall, "scene", 0.9)
    model.add("天花板", ceiling, "scene", 0.9)
    model.add_surfaces()
    quick = deepcopy(model.export())
    if len(quick["nodes"]) != 3 or quick["nodes"][-1]["kind"] != "surface":
        raise ValueError("Missing synthetic material")
    # Deliberately move the synthetic native submask within the same owner.
    # This is a fixture of the final projection step only, not an assertion
    # about which contours a production detector is allowed to move.
    final = wall & (x >= 112) & (x < 151) & (y >= 61) & (y < 101)
    final &= ~((x >= 119) & (x < 132) & (y >= 68) & (y < 81))
    raw = decode_report(quick)
    raw[:, :, 1] = np.where(final, 3, 0)
    raw[:, :, 2] = np.where(final, plastic, 0)
    native = np.repeat(np.repeat(raw, 2, axis=0), 2, axis=1)
    detailed = model.export()
    view = update_report(detailed, native, image, Atlas(detailed["nodes"]))
    np.testing.assert_array_equal(view, raw)
    detailed["mask"] = pack(view)
    detailed["native"] = {"width": w * 2, "height": h * 2, "mask": pack(native)}
    detailed["refinement"] = {
        "mode": "global+tiles",
        "width": w * 2,
        "height": h * 2,
        "columns": 2,
        "rows": 2,
        "pixels": 4 * w * h,
    }
    detailed["signature"] = "synthetic-refined-grid"
    for report, mask in ((quick, first), (detailed, final)):
        child = report["nodes"][-1]
        luma = np.percentile(gray[mask], [10, 50, 90]).round(1).tolist()
        if child["parent"] != 1 or child["luma"] != luma:
            raise ValueError("Luminance computed on the wrong mask")
    if quick["nodes"][-1]["luma"] == detailed["nodes"][-1]["luma"]:
        raise ValueError("Weak test stimulus")
    return {
        "image": base64.b64encode(cv.imencode(".png", image)[1]).decode("ascii"),
        "quick": quick,
        "detailed": detailed,
    }


class ApolloIntegration(unittest.TestCase):
    def test_global_and_projected_materials(self):
        payload = fixture()
        runner = HERE.parent / "tests" / "loki-framing.test.js"
        result = subprocess.run(
            ["node", str(runner), "--apollo-framing-fixture"],
            input=json.dumps(payload, allow_nan=False).encode("utf8"),
            capture_output=True,
            timeout=45,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf8", "replace"))
        self.assertIn(b"Global coordinates and local luminance verified", result.stdout)


if __name__ == "__main__":
    unittest.main()
