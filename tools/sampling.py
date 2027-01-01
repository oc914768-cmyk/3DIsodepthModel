"""Hamilton sampler from the previous experiment."""

import numpy as np


def allocate(c, k):
    h = c * k / c.sum()
    f = np.floor(h).astype(int)
    f[np.argsort(-(h - f), kind="stable")[: k - f.sum()]] += 1
    return f


def subsample(m, seed):
    rng = np.random.default_rng(seed)
    grid = np.clip(
        (
            (m[["x", "y"]] - m[["x", "y"]].min())
            / (m[["x", "y"]].max() - m[["x", "y"]].min())
            * 4
        )
        .to_numpy()
        .astype(int),
        0,
        3,
    )
    m = m.assign(bin=grid[:, 0] * 4 + grid[:, 1])
    ids = []
    groups = [g for _, g in m.groupby(["section", "layer"])]
    for g, k in zip(groups, allocate(np.array(list(map(len, groups))), 3000)):
        bins = [u for _, u in g.groupby("bin")]
        for u, b in zip(bins, allocate(np.array(list(map(len, bins))), k)):
            ids.extend(rng.choice(u.index, b, replace=False))
    return m.loc[sorted(ids)]
