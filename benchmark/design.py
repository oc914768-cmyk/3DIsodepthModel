"""Two sampling designs with row-level split reconstruction and training-only encodings."""

import hashlib
import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from src.design import KEEP, SEEDS, load

from .report import ROOT

LEGACY = (
    "old_M0",
    "old_M2",
    "old_Shuffle",
    "old_Ordinal",
    "old_Equal",
    "old_ZPerm",
    "old_M3",
)
COUNT = ("M2", "Shuffle", "Ordinal", "ZPerm", "S1")
MASTER = 20261229


@lru_cache(None)
def dataset(group):
    x, a = load(group)
    df = pd.read_csv(
        ROOT.parent / "data" / f"{group}.csv.gz",
        float_precision="round_trip",
        dtype={"cell_label": str},
    )
    return x, a["Y"], df


@dataclass
class Fold:
    sampling: str
    case: str
    group: str
    task: str
    fold: int
    seed: int
    tr: np.ndarray
    te: np.ndarray
    ks: np.ndarray

    @property
    def data(self):
        return dataset(self.group)

    @property
    def rows(self):
        return np.union1d(self.tr, self.te)

    def jobs(self):
        for m in LEGACY + COUNT:
            if self.task == "slice" and m.endswith("ZPerm"):
                continue
            for s in [self.seed] if m in LEGACY else [17, 29, 43]:
                yield m, s

    def check(self, row):
        x, _, _ = self.data
        for ids, n, h in (
            (self.tr, row.ntrain, row.train_sha256),
            (self.te, row.ntest, row.test_sha256),
        ):
            assert (
                len(np.unique(ids)) == len(ids) == n
                and ids.min() >= 0
                and ids.max() < len(x)
            )
            assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == h
        if self.task == "fit":
            assert np.array_equal(self.tr, self.te)
        else:
            assert not np.intersect1d(self.tr, self.te).size
        z = x[:, 2]
        zs = np.unique(z)
        if self.sampling == "uneven":
            zs = zs[KEEP[self.group]]
        np.testing.assert_allclose(self.ks, zs, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(self.rows, np.flatnonzero(np.isin(z, zs)))
        if self.task == "slice":
            assert zs[0] < row.target < zs[-1]
            np.testing.assert_array_equal(self.te, np.flatnonzero(z == row.target))
        else:
            assert len(np.unique(z[self.tr])) == len(zs)
        assert np.isclose(row.r, np.corrcoef(self.ks, np.arange(len(zs)))[0, 1])


def folds(sampling=None, case=None):
    table = pd.read_csv(ROOT / "design.csv", float_precision="round_trip")
    with np.load(ROOT / "splits.npz", allow_pickle=False) as parts:
        for r in table.itertuples():
            if sampling and r.sampling != sampling or case and r.case != case:
                continue
            a, b = [
                parts[f"{r.sampling}_{r.case}_{p}"].astype("i8")
                for p in ("train", "test")
            ]
            f = Fold(
                r.sampling,
                r.case,
                r.group,
                r.task,
                r.fold,
                r.seed,
                a,
                b,
                np.fromstring(r.Z, sep="|"),
            )
            f.check(r)
            yield f


def xy_test(x, seed):
    grid = np.clip(
        ((x[:, :2] - x[:, :2].min(0)) / np.ptp(x[:, :2], axis=0) * 6).astype(int), 0, 5
    )
    block = grid[:, 0] * 6 + grid[:, 1]
    candidates = np.unique(block[((grid >= 1) & (grid <= 4)).all(1)])
    chosen = np.random.default_rng(seed).choice(
        candidates, min(5, max(1, len(candidates) // 3)), replace=False
    )
    return np.flatnonzero(np.isin(block, chosen))


def dg_seeds(x):
    rng = random.Random(MASTER)
    seen = set()
    valid = []
    while len(valid) < 5:
        seed = rng.randrange(1, 2**31)
        if seed in seen:
            continue
        seen.add(seed)
        te = xy_test(x, seed)
        tr = np.delete(x, te, axis=0)
        if (
            len(te) >= 30
            and len(tr) >= 100
            and np.linalg.matrix_rank(tr - tr.mean(0)) == 3
        ):
            valid.append(seed)
    return valid


def reconstruct(f):
    x = f.data[0]
    z = x[:, 2]
    zs = np.unique(z)
    if f.sampling == "uneven":
        zs = zs[KEEP[f.group]]
    ids = np.flatnonzero(np.isin(z, zs))
    if f.task == "fit":
        return ids, ids
    if f.task == "cell20":
        rng = np.random.default_rng(MASTER)
        parts = [np.flatnonzero(z == v) for v in zs]
        te = np.sort(
            np.concatenate(
                [rng.choice(p, round(len(p) * 0.2), replace=False) for p in parts]
            )
        )
    elif f.task == "slice":
        assert f.seed == SEEDS[f.fold]
        if f.sampling == "original" and f.group == "DG":
            te = np.flatnonzero(np.rint(z * 10) == [46, 62, 66, 72, 78][f.fold])
        else:
            te = np.flatnonzero(z == zs[f.fold + 1])
    elif f.task == "xy":
        if f.group == "DG":
            assert f.seed == dg_seeds(x[ids])[f.fold]
            te = ids[xy_test(x[ids], f.seed)]
        else:
            assert f.seed == SEEDS[f.fold]
            te = np.intersect1d(ids, xy_test(x, f.seed))
    else:
        raise KeyError(f.task)
    return np.setdiff1d(ids, te), te


def z_permutation(f, s):
    if f.task == "slice":
        raise ValueError("Permuted Z is a seen-section control only")
    n = len(f.ks)
    if f.sampling == "original" and f.task == "xy":
        a = pd.read_csv(ROOT / "original_xy_permutations.csv")
        p = (
            np.fromstring(
                a[(a.n == int(f.group[1:])) & (a.k == f.fold)].perm.item(),
                sep="-",
                dtype=int,
            )
            - 1
        )
    else:
        rng = np.random.default_rng(np.random.SeedSequence([s, 0x5A40]))
        p = rng.permutation(n)
        while np.any(p == np.arange(n)):
            p = rng.permutation(n)
    assert np.array_equal(np.sort(p), np.arange(n)) and not (p == np.arange(n)).any()
    return p


def coordinates(f, model, seed):
    """Only f.rows may be evaluated. Unknown identities are all-zero."""
    old = model in LEGACY
    m = model.removeprefix("old_")
    x = f.data[0]
    tr = f.tr
    ks = f.ks
    z = x[:, 2]
    rank = np.abs(z[:, None] - ks).argmin(1)
    if old:
        center = (x[tr].max(0) + x[tr].min(0)) / 2
        scale = np.full(3, np.ptp(x[tr], axis=0).max() / 2)
        u = ((x - center) / scale).astype("f4")
    elif m == "S1":
        center = x[tr].mean(0)
        scale = x[tr].std(0)
        center[2] = z[tr].min()
        scale[2] = np.ptp(z[tr])
        u = ((x - center) / scale).astype("f4")
    else:
        scale = x[tr, :2].std(0)
        u = (x[:, :2] - x[tr, :2].mean(0)) / scale
    if m == "M0":
        u[:, 2] = 0
    elif m in ("M2", "Shuffle"):
        cats = np.unique(rank[tr])
        order = np.arange(len(cats))
        if m == "Shuffle":
            rng = np.random.default_rng(np.random.SeedSequence([seed, 0x4D325348]))
            while np.array_equal(order, np.arange(len(cats))):
                order = rng.permutation(len(cats))
        hot = (rank[:, None] == cats[order]).astype("f4")
        assert (hot[tr].sum(1) == 1).all()
        if f.task == "slice":
            assert not hot[f.te].any()
        u = np.c_[u[:, :2], hot]
        scale = np.r_[scale[:2], np.ones(len(cats))]
    elif m == "Equal":
        u[:, 2] = np.linspace(u[tr, 2].min(), u[tr, 2].max(), len(ks), dtype="f8")[rank]
    elif m == "Ordinal":
        if old:
            scale[:2] = np.ptp(x[tr, :2], axis=0).max() / 2
            u[:, :2] = (x[:, :2] - center[:2]) / scale[:2]
        u = np.c_[u[:, :2], rank + 1]
    elif m == "ZPerm":
        v = ks[z_permutation(f, seed)[rank]]
        if old:
            u[:, 2] = (v - center[2]) / scale[2]
        else:
            u = np.c_[u, (v - v[tr].mean()) / v[tr].std()]
    elif m not in ("M3", "S1"):
        raise KeyError(model)
    return u.astype("f4"), scale
