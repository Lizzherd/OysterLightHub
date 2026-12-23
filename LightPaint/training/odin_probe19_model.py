"""Odin 1.9.0. A single upper crop goes into each forward pass.

All paired-illumination information is restricted to training objectives.
Scene mean images, probe coordinates, exposed levels, light indices and
building identities are never passed to the network. Group normalization
also keeps different images separate within the optimization batch.
"""

import numpy as np
from odin_probe_data import LEVELS


def order(rng, scenes):
    """Five random groups of five per scene. Visit every training crop once."""
    if LEVELS != 25:
        raise ValueError("Expected the MIT 25-exposure sequence")
    indices = np.arange(scenes * LEVELS).reshape(scenes, LEVELS)
    groups = rng.permuted(indices, axis=1).reshape(-1, 5)
    return groups[rng.permutation(len(groups))]


def graph(torch, branch):
    nn = torch.nn
    F = nn.functional
    if branch not in ("paired", "shading"):
        raise ValueError("Unknown architecture")

    class Block(nn.Module):
        def __init__(self, a, b, stride=1):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(a, b, 3, stride=stride, padding=1, bias=False),
                nn.GroupNorm(4, b),
                nn.SiLU(),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.GroupNorm(4, b),
            )
            self.skip = (
                nn.Identity() if a == b and stride == 1 else nn.Conv2d(a, b, 1, stride, bias=False)
            )

        def forward(self, x):
            return F.silu(self.skip(x) + self.layers(x))

    class Direction(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Sequential(
                nn.Conv2d(8, 16, 5, stride=2, padding=2, bias=False),
                nn.GroupNorm(4, 16),
                nn.SiLU(),
                Block(16, 24, 2),
            )
            self.last = nn.Sequential(Block(24, 32, 2), Block(32, 32))
            self.field = nn.Conv2d(32, 1, 1) if branch == "shading" else None
            # The global response and a coarse left-right difference are
            # separated so the sign need not follow the brightest wall.
            self.head = nn.Sequential(
                nn.Linear(32 * 2 + 24, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 5)
            )

        @staticmethod
        def features(x):
            x = x[:, None].float() / 255
            log = torch.log(x + 0.08)

            def avg(size):
                return F.avg_pool2d(log, size, 1, size // 2, count_include_pad=False)

            fine = avg(3)
            mid = avg(9)
            broad = F.interpolate(
                F.avg_pool2d(log, 12), size=x.shape[-2:], mode="bilinear", align_corners=False
            )
            pad = F.pad(log, (1, 1, 1, 1), mode="replicate")
            left = pad[:, :, 1:-1, :-2]
            right = pad[:, :, 1:-1, 2:]
            top = pad[:, :, :-2, 1:-1]
            bottom = pad[:, :, 2:, 1:-1]
            dx, dy = right - left, bottom - top
            centered = log - log.mean((2, 3), keepdim=True)
            return torch.cat(
                [
                    centered * 2,
                    (log - fine) * 6,
                    (fine - mid) * 5,
                    (mid - broad) * 4,
                    dx * 3,
                    dy * 3,
                    (right + left - 2 * log) * 4,
                    (bottom + top - 2 * log) * 4,
                ],
                dim=1,
            ).clamp(-4, 4)

        def forward(self, x):
            features = self.first(self.features(x))
            encoded = self.last(features)
            left, right = encoded.chunk(2, dim=3)
            pooled = torch.cat(
                [encoded.mean((2, 3)), (right - left).mean((2, 3)), features.mean((2, 3))], 1
            )
            heads = self.head(pooled)
            shading = self.field(encoded)[:, 0] if self.training and self.field is not None else None
            return heads, shading

    return Direction()


def supervision(torch, images):
    """Construct a training-only smooth relative log-shading map per frame."""
    level = torch.nn.functional.avg_pool2d(images[:, None].float() / 255, 8)[:, 0]
    log = torch.log(level + 0.08)
    log -= log.mean((1, 2), keepdim=True)
    per_scene = log.view(-1, LEVELS, 6, 12)
    return (per_scene - per_scene.mean(1, keepdim=True)).reshape(-1, 6, 12).clamp(-1, 1) * 3


def step(torch, net, raw, target, shading):
    """Use shared photometric jitter within each five-view training group."""
    F = torch.nn.functional
    groups = len(raw) // 5
    aug = torch.rand((groups, 4), device=raw.device).repeat_interleave(5, dim=0)
    flip = aug[:, 0] > 0.5
    images = torch.where(flip[:, None, None], raw.flip(-1), raw).float()
    delta = 0.82 + 0.36 * aug[:, 1, None, None]
    images = 255 * (images / 255).pow(delta)
    images = images * (0.88 + 0.24 * aug[:, 2, None, None]) - 6 + 12 * aug[:, 3, None, None]
    horiz = torch.where(flip, -target[:, 0], target[:, 0])
    cls = (horiz > -0.1).long() + (horiz >= 0.1).long()
    heads, field = net(images.clamp(0, 255))
    x, y = horiz / 0.12, (target[:, 1] + 0.14) / 0.09
    err = (heads[:, 0] - x).view(-1, 5)
    centered = err - err.mean(1, keepdim=True)
    loss = F.smooth_l1_loss(heads[:, 0], x, beta=0.4)
    loss = loss + 0.45 * F.smooth_l1_loss(centered, torch.zeros_like(centered), beta=0.4)
    loss = loss + 0.17 * F.smooth_l1_loss(heads[:, 1], y, beta=0.5)
    loss = loss + 0.32 * F.cross_entropy(heads[:, 2:], cls, label_smoothing=0.025)
    if field is not None:
        z = torch.where(flip[:, None, None], shading.flip(-1), shading)
        loss = loss + 0.45 * F.smooth_l1_loss(field, z, beta=0.35)
    return loss


def predict(torch, net, images):
    """Output a signed scalar. Reflection gives exactly opposite predictions."""
    net.eval()
    out = []
    with torch.inference_mode():
        for x in images.split(96):
            both = torch.cat([x, x.flip(-1)])
            heads, _ = net(both)
            a, b = heads.chunk(2)
            reg = 0.06 * (a[:, 0] - b[:, 0])
            prob = 0.5 * (a[:, 2:].softmax(1) + b[:, 2:].softmax(1).flip(-1))
            # E[contrast] of the two strong classes, with the central class
            # contributing no horizontal contrast. Same units as regression.
            ordinal = 0.18 * (prob[:, 2] - prob[:, 0])
            out.append(torch.stack([reg, ordinal], 1))
    return torch.cat(out).cpu().numpy().astype(float)
