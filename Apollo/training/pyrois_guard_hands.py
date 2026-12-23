"""Optional research-only hand corroboration. No model downloads or body edits.

Use the two official OpenCV Zoo MediaPipe-compatible 2023feb ONNX exports
from the private lab. Their SHA-256 digests are the upstream LFS pointers.
Interpret the decoder outputs locally. Neither the landmarks nor model
weights are sent to the project, persisted in a report or used to fit Sif.
"""

import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

PALM = "palm_detection_mediapipe_2023feb.onnx"
POSE = "handpose_estimation_mediapipe_2023feb.onnx"
DIGEST = {
    PALM: "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c",
    POSE: "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c",
}


def checked(directory, name):
    path = Path(directory) / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST[name]:
        raise ValueError("Unverified optional hand model")
    return str(path)


def grid():
    rows = []
    for n, anchors in [(24, 2), (12, 6)]:
        indices = np.indices((n, n), dtype=np.float32)[::-1].reshape(2, -1).T
        rows.append(np.repeat((indices + 0.5) * (192 / n), anchors, axis=0))
    return np.concatenate(rows)


def view(rgb, center, span, dimensions, frame=None):
    basis = np.eye(2) if frame is None else frame
    transform = basis * (dimensions / span)
    affine = np.column_stack((transform, dimensions * 0.5 - transform @ center))
    patch = cv.warpAffine(rgb, affine, (dimensions, dimensions), flags=cv.INTER_LINEAR)
    return patch, cv.invertAffineTransform(affine)


def map_grid(coordinates, inverse):
    return coordinates @ inverse[:, :2].T + inverse[:, 2]


def run(net, rgb):
    x = (rgb.astype(np.float32) / 255.0)[None]
    return net.run(None, {net.get_inputs()[0].name: x})


class Hands:
    def __init__(self, path):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        opt.enable_cpu_mem_arena = False
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.palm, self.hand = [
            ort.InferenceSession(checked(path, k), opt, providers=["CPUExecutionProvider"])
            for k in (PALM, POSE)
        ]
        self.grid = grid()

    def palms(self, rgb, center, span):
        source, inv = view(rgb, center, span, 192)
        loc, raw = run(self.palm, source)
        if loc.shape != (1, 2016, 18) or raw.shape != (1, 2016, 1):
            raise ValueError("Palm export changed")
        scores = 1 / (1 + np.exp(-np.clip(raw[0, :, 0], -40, 40)))
        picked = []
        for i in np.argsort(-scores):
            if scores[i] < 0.42 or len(picked) >= 4:
                break
            size = max(loc[0, i, 2:4]) * span / 192
            at = map_grid(self.grid[i] + loc[0, i, :2], inv)
            if size < 15 or any(np.linalg.norm(at - p) < 0.5 * max(a, size) for p, a in picked):
                continue
            picked.append((at, size))
            keys = map_grid(self.grid[i] + loc[0, i, 4:].reshape(7, 2), inv)
            yield scores[i], keys

    def points(self, rgb, palm):
        direction = palm[2] - palm[0]
        norm = np.linalg.norm(direction)
        if norm < 8:
            return
        x, y = direction / norm
        basis = np.array([[-y, x], [-x, -y]])
        aligned = palm @ basis.T
        lo, hi = aligned.min(0), aligned.max(0)
        span = float(3 * np.max(hi - lo))
        center = ((lo + hi) / 2 - [0, 0.4 * (hi[1] - lo[1])]) @ basis
        patch, inverse = view(rgb, center, span, 224, basis)
        loc, presence, _, _ = run(self.hand, patch)
        confidence = float(presence[0, 0])
        if confidence < 0.70 or not np.isfinite(loc).all():
            return
        points = map_grid(loc.reshape(21, 3)[:, :2], inverse)
        residual = np.linalg.norm(points[[0, 5, 9, 13, 17]] - palm[:5], axis=1)
        if np.median(residual) > span * 0.12:
            return
        return confidence, points

    def infer(self, rgb, det):
        h, w = rgb.shape[:2]
        x, y, bw, bh, _ = det
        views = [((w / 2, h / 2), max(w, h)), ((x, y + 0.28 * bh), 3.2 * max(bh, bw))]
        poses = []
        for center, span in views:
            for raw, keys in self.palms(rgb, np.asarray(center), span):
                pred = self.points(rgb, keys)
                if pred is not None:
                    conf, points = pred
                    poses.append((raw * conf, points))
        accepted = []
        for strength, points in sorted(poses, key=lambda a: -a[0]):
            if any(
                np.linalg.norm(points[9] - other[9]) < 0.4 * np.linalg.norm(points[0] - points[9])
                for other in accepted
            ):
                continue
            accepted.append(points)
        return accepted


def projected_fingers(points, where):
    """Return a sparse finger interior hint, never a whole-hand segmentation."""
    sy, sx = where
    mask = np.zeros((sy.stop - sy.start, sx.stop - sx.start), np.uint8)
    for pt in points:
        local = pt - [sx.start, sy.start]
        length = float(np.linalg.norm(local[0] - local[9]))
        if not 8 <= length <= 2 * max(mask.shape):
            continue
        p = np.rint(local).astype(np.int32)
        for base in [1, 5, 9, 13, 17]:
            thickness = max(1, round(length * (0.15 if base == 1 else 0.115)))
            cv.polylines(mask, [p[base : base + 4]], False, 1, thickness)
    return mask.astype(bool)
