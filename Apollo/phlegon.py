"""Frozen DMS46 correctness calibration for confirmed indoor backgrounds.

The caller first applies the original unknown and character masks. No class
selection, image access, extra neural inference or network operation happens here.
"""
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .labels import MATERIAL_KEYS
else:
    from labels import MATERIAL_KEYS


HERE = Path(__file__).resolve().parent
ASSET = HERE / 'assets' / 'phlegon-adapter.json'
SCHEMA = 'OysterLightLab/Apollo/Phlegon/1'
DMS_SHA256 = '4261c0d88922c48116c4f5c4d5a04f6be25077d5b6840b2ff7f0aa068b5d9421'
LABEL_SHA256 = '471784426ddb8397a1fb6e9fc83ffb1b2de189242cb23cabe96ab6099e0d221f'
FLOOR = .35
EPS = 1e-6
PROTECTED = frozenset((0, 9, 20, 32))  # unknown, clutter, hair, skin
SLOPE = (.05, 3.)
INTERCEPT = (-5., 5.)


def logit(values):
    p = np.clip(np.asarray(values, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def compile_adapter(record):
    """Check the source model, taxonomy and every coefficient before use."""
    if (not isinstance(record, dict) or record.get('format') != SCHEMA
            or record.get('scope') != 'indoor-background'
            or record.get('dmsSha256') != DMS_SHA256
            or record.get('labelSha256') != LABEL_SHA256
            or sha256('|'.join(MATERIAL_KEYS).encode()).hexdigest() != LABEL_SHA256
            or record.get('rawFloor') != FLOOR or record.get('epsilon') != EPS):
        raise ValueError('Incompatible Phlegon adapter')
    terms = record.get('classes')
    if not isinstance(terms, list) or not terms:
        raise ValueError('Missing Phlegon coefficients')
    lookup = np.zeros((len(MATERIAL_KEYS), 2), dtype=np.float64)
    for entry in terms:
        if not isinstance(entry, dict):
            raise ValueError('Invalid Phlegon row')
        i, a, b = entry.get('id'), entry.get('slope'), entry.get('intercept')
        if (type(i) is not int or not 1 <= i < len(lookup) or i in PROTECTED
                or entry.get('key') != MATERIAL_KEYS[i] or lookup[i, 0] != 0
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in (a, b))
                or not SLOPE[0] <= a <= SLOPE[1]
                or not INTERCEPT[0] <= b <= INTERCEPT[1]):
            raise ValueError('Invalid Phlegon coefficient')
        lookup[i] = (a, b)
    lookup.setflags(write=False)
    return lookup


@lru_cache(maxsize=1)
def _deployed():
    # A missing, corrupt or incompatible optional adapter leaves base scores intact.
    try:
        source = json.loads((HERE / 'models.json').read_text('utf8'))
        if source['material']['sha256'] != DMS_SHA256:
            return None
        return compile_adapter(json.loads(ASSET.read_text('utf8')))
    except (OSError, ValueError, OverflowError, KeyError, TypeError):
        return None


def available():
    return _deployed() is not None


def apply_table(ids, confidences, table):
    ids, scores = np.asarray(ids), np.asarray(confidences)
    if ids.shape != scores.shape:
        raise ValueError('DMS IDs and scores must have identical shapes')
    if ids.dtype.kind not in 'iu' or scores.dtype.kind != 'f':
        raise TypeError('Expected integer DMS IDs and floating point scores')
    if (np.any(ids < 0) or np.any(ids >= len(MATERIAL_KEYS))
            or not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError('DMS IDs must be 0..46 and probabilities finite in [0,1]')
    result = scores.copy()
    if table is None:
        return result
    use = (scores >= FLOOR) & (table[ids, 0] != 0)
    if np.any(use):
        key = ids[use]
        z = table[key, 0] * logit(scores[use]) + table[key, 1]
        result[use] = 1 / (1 + np.exp(-z))
    return result


def calibrate(ids, confidences):
    """Return an independent, same-shaped score array. IDs stay unchanged.

    Restrict inputs to confirmed indoor background pixels or set every protected
    position's ID to 0 in a separate array. The output is an estimate that the
    existing top class is correct, not a new segmentation or a softmax vector.
    """
    return apply_table(ids, confidences, _deployed())
