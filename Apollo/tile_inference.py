"""Bounded, ordered inference for overlapping windows of the original RGB image.

One model set is shared. Separate stages may overlap across tiles, while a
session (including DirectML and the mutable face detector) is never re-entered.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from threading import Lock
from typing import NamedTuple

from inference import cv, np
from labels import BODY, FACE


class Window(NamedTuple):
    x: int
    y: int
    w: int
    h: int

    @property
    def roi(self):
        return np.s_[self.y:self.y+self.h, self.x:self.x+self.w]

    def weights(self, width, height, margin):
        def ramp(start, length, total):
            a = np.arange(length, dtype=np.float32) + .5
            t = np.ones(length, np.float32)
            if start > 0:
                t = np.minimum(t, a / margin)
            if start + length < total:
                t = np.minimum(t, (length - a) / margin)
            return t * t * (3. - 2. * t)
        return ramp(self.y, self.h, height)[:, None] * ramp(self.x, self.w, width)[None, :]


def grid(width, height, size=1024, overlap=256):
    if not 0 < overlap <= size // 2 or min(width, height) < 1:
        raise ValueError('Invalid tile grid')
    def offsets(total):
        if total <= size:
            return [0]
        n = math.ceil((total-size)/(size-overlap))
        return [round(j*(total-size)/n) for j in range(n+1)]
    return [Window(x, y, min(width, size), min(height, size))
            for y in offsets(height) for x in offsets(width)]


def parallel(jobs, evaluate, workers):
    """Keep at most workers tiles live. Consume in fixed order for reproducibility."""
    if workers not in (1, 2, 3):
        raise ValueError('Choose 1, 2 or 3 pipelines')
    if workers == 1:
        yield from map(evaluate, jobs)
        return
    queue = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='Apollo') as pool:
        for job in jobs:
            queue.append(pool.submit(evaluate, job))
            if len(queue) == workers:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


# The source networks use different label orders. Keep face/gear results in
# one small vocabulary for tile voting. 0 always means abstain.
PARTS = list(dict.fromkeys([*BODY, *FACE, '鞋']))
_CLOTHES = ['背景', '帽子', '头发', '眼镜', '上衣', '半身裙', '裤子', '连衣裙',
            '腰带', '鞋', '鞋', '面部', '腿', '腿', '手臂', '手臂', '包袋', '围巾']
_GEAR = np.asarray([PARTS.index(v) for v in _CLOTHES], np.uint8)
_FACE = np.asarray([PARTS.index(v) for v in FACE], np.uint8)
_GEAR[11] = 0
_FACE[16] = 0


def quantize(p):
    return np.clip(p * 255 + .5, 0, 255).astype(np.uint8)


@dataclass
class Evidence:
    scene: object
    certainty: object
    objects: object
    scores: object
    material: object
    reliability: object
    parts: object
    confidence: object
    parsed: bool
    faces: int


class Detector:
    def __init__(self, model):
        self.model = model
        self.scene = Lock()
        self.objects = Lock()
        self.parts = Lock()
        self.material = Lock()
        self.faces = Lock()

    def predict(self, rgb, person_hint=False):
        net = self.model
        h, w = rgb.shape[:2]
        # A local zoom can change the predicted class. Ownership is decided
        # only after all overlapping windows have voted.
        with self.scene:
            sem, conf = net.scene(rgb, eous_full_frame=False)
        with self.objects:
            instances = net.instances(rgb)
        obj = np.zeros((h,w), np.uint8)
        score = np.zeros_like(obj)
        for key, prob, mask in sorted(instances, key=lambda t: -np.count_nonzero(t[2])):
            obj[mask] = key
            score[mask] = min(255, round(255*prob))
        del instances
        with self.material:
            mat, mc = net.material(rgb)
        body = np.zeros_like(obj)
        level = np.zeros_like(obj)
        people = (obj == 1) | ((sem == 12) & (conf > .40))
        with self.faces:
            faces = net.faces(rgb)
        parsed = bool(person_hint or people.mean() > .003 or faces)
        if parsed:
            with self.parts:
                body, p, gear, q = net.person(rgb)
            flags = (_GEAR[gear] != 0) & (q >= .72) & ((body == 0) | (q > p + .12))
            body[flags] = _GEAR[gear[flags]]
            p[flags] = q[flags]
            p[body == 0] = 0.
            level = quantize(p)
            for detection in faces:
                with self.faces:
                    where, seg, prob = net.face_parts(rgb, detection)
                labels = _FACE[seg]
                cx, cy, sw, sh, _ = detection
                yy, xx = np.ogrid[:seg.shape[0], :seg.shape[1]]
                d = ((xx+where[1].start-cx)/sw)**2 + ((yy+where[0].start-cy)/sh)**2
                good = (labels != 0) & (prob > .43) & (d < .65)
                body[where][good] = labels[good]
                level[where][good] = quantize(prob[good])
        return Evidence(sem,quantize(conf),obj,score,mat,quantize(mc),body,level,parsed,len(faces))
