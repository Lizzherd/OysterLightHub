"""Stitch the complete native frame by weighted categorical voting.

The tiles never create permanent IDs. The global pass owns identity, and
class votes, never arithmetic means of label numbers, drive a second pass.
"""
from collections import Counter
from dataclasses import dataclass

from inference import np
from labels import COCO, SCENE
from tile_inference import grid, parallel, Window

OBJECTS = list(dict.fromkeys(['', *SCENE, *COCO.values()]))
_ADE = np.asarray([OBJECTS.index(t) for t in SCENE], np.uint8)
_COCO = np.zeros(256, np.uint8)
for i, label in COCO.items():
    _COCO[i] = OBJECTS.index(label)


@dataclass
class Votes:
    owner: object
    owner_q: object
    part: object
    part_q: object
    material: object
    material_q: object

    @classmethod
    def allocate(cls, width, height):
        return cls(*(np.zeros((height, width), np.uint8) for _ in range(6)))


def combine(evidence):
    """Use instance evidence when specific, retain scene coverage everywhere."""
    e = evidence
    primary = _ADE[e.scene]
    q = e.certainty.copy()
    override = (e.scores >= 134) & (_COCO[e.objects] != 0) & (
        (e.scores >= 179) | (q < 147) | (primary == _COCO[e.objects]))
    primary[override] = _COCO[e.objects[override]]
    q[override] = np.maximum(e.scores[override], np.where(
        _ADE[e.scene[override]] == primary[override], q[override], 0))
    return Votes(primary, q, e.parts, e.confidence, e.material, e.reliability)


def blend(cell, pieces, output, coverage):
    """At most a few contributors per cell. Abstentions cannot vote a class in."""
    dst = cell.roi
    mass = np.zeros((cell.h, cell.w), np.float32)
    hits = np.zeros_like(mass, np.uint8)
    views = []
    for window, votes, weight in pieces:
        x, y = cell.x-window.x, cell.y-window.y
        w, h = min(window.w-x,cell.w), min(window.h-y,cell.h)
        if w <= 0 or h <= 0:
            continue
        assert min(x, y) >= 0
        tile, area = np.s_[y:y+h, x:x+w], np.s_[:h,:w]
        scale = weight[tile]
        mass[area] += scale
        hits[area] += 1
        views.append((votes,tile,area,scale))
    if np.any(mass <= 0):
        raise ValueError('Uncovered source pixels')
    coverage['pixels'] += mass.size
    coverage['overlapPixels'] += int(np.count_nonzero(hits > 1))
    for key in ('owner', 'part', 'material'):
        best = np.zeros_like(mass)
        winner = np.zeros_like(hits)
        conflict = np.zeros_like(hits, bool)
        ballots = []
        for v, sl, area, w in views:
            label = getattr(v, key)[sl]
            q = getattr(v, key+'_q')[sl]
            strength = w * q
            # Include support from *all* previous matching votes, even when
            # an earlier vote was not the winner at this position.
            total = strength.copy()
            for prev, weight in ballots:
                a, b = min(prev.shape[0],label.shape[0]), min(prev.shape[1],label.shape[1])
                sub = np.s_[:a,:b]
                same = label[sub] == prev[sub]
                total[sub] += weight[sub] * same
                if key == 'owner':
                    conflict[sub] |= (~same & (weight[sub] > .18*255) & (strength[sub] > .18*255))
            active = (total > best[area]) & (label != 0)
            np.copyto(best[area], total, where=active)
            np.copyto(winner[area], label, where=active)
            ballots.append((label,strength))
        if key == 'owner':
            coverage['disputedPixels'] += int(np.count_nonzero(conflict))
        getattr(output,key)[dst] = winner
        getattr(output,key+'_q')[dst] = np.clip(best/mass + .5, 0, 255).astype(np.uint8)


def collect(rgb, people, detector, workers=2, size=1024, overlap=256):
    height, width = rgb.shape[:2]
    jobs = grid(width,height,size,overlap)
    xs, ys = sorted({job.x for job in jobs}), sorted({job.y for job in jobs})
    def spans(starts, end):
        return {a:b-a for a,b in zip(starts, starts[1:]+[end])}
    xstep, ystep = spans(xs, width), spans(ys, height)
    output = Votes.allocate(width,height)
    details = Counter(tiles=len(jobs), rows=len(ys), columns=len(xs), size=size, overlap=overlap,
                      workers=min(workers,len(jobs)), personTiles=0, faceViews=0)
    def run(job):
        hint = np.count_nonzero(people[job.roi]) > job.w*job.h*.003
        evidence = detector.predict(rgb[job.roi], bool(hint))
        return combine(evidence), evidence.parsed, evidence.faces

    # At each sorted start coordinate, no future tile can reach the interior
    # of this cell. Emit it once and discard rows as soon as they expire.
    active = []
    for job,(votes,parsed,faces) in zip(jobs,parallel(jobs,run,workers),strict=True):
        details['personTiles'] += int(parsed)
        details['faceViews'] += int(faces)
        if not job.x:
            active = [v for v in active if v[0].y+v[0].h > job.y]
        cell = Window(job.x,job.y,xstep[job.x],ystep[job.y])
        active.append((job,votes,job.weights(width,height,overlap)))
        blend(cell, [z for z in active if z[0].x <= job.x < z[0].x+z[0].w], output, details)
    if details['pixels'] != width*height:
        raise ValueError('Overlapping output cells')
    return output, dict(details)
