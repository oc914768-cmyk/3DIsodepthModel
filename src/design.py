"""Frozen section selection, held-out IDs, and the two coordinate encodings."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
KEEP = {"DG": [0, 10, 11, 12, 13, 14, 15], "D7": [0, 3, 4, 5, 6], "D8": [0, 3, 4, 5, 6]}
SEEDS = [1617125625, 847197450, 1830681014, 1472707255, 358495469]


def load(group):
    df = pd.read_csv(
        ROOT / f"data/{group}.csv.gz",
        dtype={"cell_label": str},
        float_precision="round_trip",
    )
    with np.load(ROOT / f"data/{group}.npz", allow_pickle=False) as f:
        a = dict(f)
    y = a["Y"]
    x = df[["x", "y", "z"]].to_numpy()
    assert y.shape == ((24894 if group == "DG" else 3000), 500)
    assert np.issubdtype(y.dtype, np.integer) and y.min() >= 0 and (y.sum(1) > 0).all()
    assert np.isfinite(x).all() and np.array_equal(df.cell_label, a["ids"])
    assert df.cell_label.is_unique and len(set(a["genes"])) == 500
    assert (
        df.groupby("section").z.nunique().max() == 1
        and df.groupby("z").section.nunique().max() == 1
    )
    return x, a


def cases():
    return [f"{g}_slice_{i}" for g, v in KEEP.items() for i in range(len(v) - 2)]


def split(case):
    group, _, i = case.split("_")
    i = int(i)
    x, a = load(group)
    knots = np.unique(x[:, 2])[KEEP[group]]
    rows = np.flatnonzero(np.isin(x[:, 2], knots))
    # These ranks include the test position, even though its expression is hidden.
    rank = np.searchsorted(knots, x[rows, 2])
    tr = np.flatnonzero(rank != i + 1)
    te = np.flatnonzero(rank == i + 1)
    assert len(tr) and len(te) and not np.intersect1d(tr, te).size
    assert np.array_equal(np.unique(rank[tr]), np.delete(np.arange(len(knots)), i + 1))
    ref = pd.read_csv(ROOT / "reference/design.csv").set_index("case").loc[case]
    digest = hashlib.sha256("\n".join(a["ids"][rows[te]]).encode()).hexdigest()
    assert (digest, len(tr), len(te), SEEDS[i]) == (
        ref.test_hash,
        ref.ntrain,
        ref.ntest,
        ref.seed,
    )
    assert np.isclose(knots[i + 1], ref.target) and np.isclose(
        np.corrcoef(knots, np.arange(len(knots)))[0, 1], ref.r
    )
    return x[rows], a, rows, tr, te, rank, SEEDS[i]


def inputs(x, tr, rank):
    lo, hi = x[tr].min(0), x[tr].max(0)
    center = (lo + hi) / 2
    scale = np.full(3, (hi - lo).max() / 2)
    physical = ((x - center) / scale).astype("f4")
    ordinal = physical.copy()
    ordinal[:, 2] = np.linspace(
        physical[tr, 2].min(),
        physical[tr, 2].max(),
        int(rank.max()) + 1,
        dtype=np.float64,
    )[rank]
    assert np.array_equal(physical[:, :2], ordinal[:, :2])
    return {"M2": ordinal, "M3": physical}, center, scale


def coverage(x, rank, te):
    target = rank[te[0]]
    distances = [
        cKDTree(x[rank == u, :2]).query(x[te, :2], 3)[0].mean(1)
        for u in (target - 1, target + 1)
    ]
    return (np.asarray(distances) <= 0.16).all(0)
