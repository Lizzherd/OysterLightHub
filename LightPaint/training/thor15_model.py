"""A two-class spatial residual. No mask, region box, source or target as input."""

import numpy as np
from thor14_evaluate import act, linear
from thor15_data import CLASSES, old, plan, require


def neighbourhood(grid):
    """Pair each of 64 RGB-derived tokens with the mean in its own 3x3 window."""
    n = len(grid)
    x = grid.reshape(n, 8, 8, -1)
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    avg = sum(padded[:, j : j + 8, i : i + 8, :] for j in range(3) for i in range(3)) / 9
    return np.concatenate([grid, avg.reshape(grid.shape)], axis=2).astype(np.float32)


def inputs(block, rows):
    indices = [CLASSES.index(name) for name in block.labels[rows]]
    c = np.eye(len(CLASSES), dtype=np.float32)[indices]
    scales = np.array(plan()["training"]["scales"])
    u = block.current[rows, :, 1] / scales
    diff = (block.base[rows, :, 1] - block.current[rows, :, 1]) / scales
    return (
        neighbourhood(block.tokens[block.key[rows]]),
        block.z[rows],
        c,
        u.astype(np.float32),
        diff.astype(np.float32),
    )


def examples(blocks, cfg):
    data, info = [], {}
    for b in blocks:
        require(b.part == "train" and b.aux is not None, "Only training masks are allowed here")
        rows = b.use
        n = int(rows.sum())
        target = np.zeros((n, 5), np.float32)
        target[:, : b.dim] = (b.y[rows] - b.current[rows, : b.dim, 1]) / np.asarray(cfg["scales"])[
            : b.dim
        ]
        mask = np.zeros_like(target)
        mask[:, : b.dim] = 1
        wt = old.weight(b.group[rows])
        wt = (wt / wt.mean()) * (1 if b.domain == "portrait" else cfg["publicWeight"])
        data.append((*inputs(b, rows), target, mask, b.aux[rows], wt.astype(np.float32)))
        info[b.domain] = dict(
            groups=len(set(b.group[rows])),
            active=n,
            images=len(set(b.key[rows])),
            cache=b.info["digest"],
            regions={key: int(((b.labels == key) & rows).sum()) for key in CLASSES},
        )
    arrays = [np.concatenate(pair) for pair in zip(*data, strict=True)]
    require(
        all(x.dtype == np.float32 and np.isfinite(x).all() for x in arrays), "Invalid training values"
    )
    require(np.allclose(arrays[-2].sum(1), 1, atol=1e-5), "Class distribution changed")
    return arrays, info


def network(torch):
    nn = torch.nn

    class Spatial(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = nn.Linear(36, 32)
            self.vote = nn.Linear(32, 2)
            self.head = nn.Linear(34 + 2 + 5 + 5 + 5 + 18 + 18, 20)
            self.out = nn.Linear(20, 5)
            nn.init.normal_(self.out.weight, std=0.005)
            nn.init.zeros_(self.out.bias)

        def forward(self, x, z, c, u, d):
            scores = self.vote(nn.functional.silu(self.local(x)))
            logp = nn.functional.log_softmax((scores * c[:, None, :]).sum(2), dim=1)
            p = logp.exp()
            g = x[:, :, :18]
            mean = (g * p[:, :, None]).sum(1)
            centered = g - mean[:, None, :]
            var = (centered.square() * p[:, :, None]).sum(1)
            sd = (var + 0.0001).sqrt()
            # A physically motivated estimate from relative luma, local RMS contrast
            # and red-minus-blue. The second head learns systematic biases of this proxy.
            offset = centered[:, :, 3] * 1.6
            detail = (p * g[:, :, 7].square()).sum(1)
            high = (2 * (p * offset.clamp_min(0).square()).sum(1) + detail + 0.0001).sqrt()
            low = (2 * (p * offset.clamp_max(0).square()).sum(1) + detail + 0.0001).sqrt()
            luma = 2 * mean[:, 3] - u[:, 0]
            proxy = torch.stack(
                [
                    luma,
                    1.55 * high - u[:, 1],
                    1.55 * low - u[:, 2],
                    1.6 * mean[:, 8] - u[:, 3],
                    luma * (32 / 36),
                ],
                1,
            )
            h = torch.cat([z, c, u, d, proxy, mean, sd], 1)
            return self.out(nn.functional.silu(self.head(h))) + 0.35 * proxy, logp

        def export(self):
            def array(x):
                return x.detach().cpu().numpy().astype(np.float64).round(8).tolist()

            return {
                name: [array(layer.weight), array(layer.bias)] for name, layer in self.named_children()
            }

    return Spatial()


def predict(weights, x, z, c, u, d):
    """Independent NumPy replay of the actual learned correction."""
    scores = linear(act(linear(x, weights["local"])), weights["vote"])
    logits = np.sum(scores * c[:, None, :], axis=2)
    w = np.exp(logits - logits.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    g = x[:, :, :18]
    mean = np.sum(g * w[:, :, None], axis=1)
    ctr = g - mean[:, None, :]
    sd = np.sqrt(np.sum(ctr * ctr * w[:, :, None], axis=1) + 0.0001)
    offset = ctr[:, :, 3] * 1.6
    detail = np.sum(w * g[:, :, 7] ** 2, axis=1)
    high = np.sqrt(2 * np.sum(w * np.maximum(offset, 0) ** 2, axis=1) + detail + 0.0001)
    low = np.sqrt(2 * np.sum(w * np.minimum(offset, 0) ** 2, axis=1) + detail + 0.0001)
    luma = 2 * mean[:, 3] - u[:, 0]
    proxy = np.stack(
        [
            luma,
            1.55 * high - u[:, 1],
            1.55 * low - u[:, 2],
            1.6 * mean[:, 8] - u[:, 3],
            luma * (32 / 36),
        ],
        axis=1,
    )
    h = np.concatenate([z, c, u, d, proxy, mean, sd], axis=1)
    return linear(act(linear(h, weights["head"])), weights["out"]) + 0.35 * proxy


def adjustments(block, ensemble):
    require(len(ensemble) == len(plan()["training"]["seeds"]), "Expected two seeds")
    result = np.zeros((len(block.labels), 5))
    rows = np.flatnonzero(block.use)
    for k in range(0, len(rows), 256):
        use = rows[k : k + 256]
        args = inputs(block, use)
        result[use] = np.mean([predict(weights, *args) for weights in ensemble], axis=0)
    return result * np.asarray(plan()["training"]["scales"])
